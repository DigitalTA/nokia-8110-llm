// Pure-JS inference engine for TinyStories-1M on KaiOS 2.5.
// No asm.js/WASM: KaiOS 2.5 has neither WebAssembly nor reliable asm.js,
// so this is plain JavaScript over typed arrays.
//
// Model binary format (see src/export_model.py):
//   "TNLLM001" + 8 uint32 dims + 8 attention-type bytes + tensors
//   tensor: uint32 name_len, name, uint8 dtype (0=int8, 1=fp32),
//           uint32 n, float32 scale, data
var LLM = (function () {
  "use strict";

  var NLAYERS = 8;
  var NHEADS = 16;
  var HEAD_DIM = 4;
  var HIDDEN = 64;
  var INTER = 256;
  var VOCAB = 50257;
  var MAXSEQ = 256;

  function u32(dv, off) {
    return dv.getUint32(off, true);
  }

  function load(modelBuf) {
    var dv = new DataView(modelBuf);
    var bytes = new Uint8Array(modelBuf);
    if (bytes[0] !== 84 || bytes[1] !== 78 || bytes[2] !== 76 ||
        bytes[3] !== 76 || bytes[4] !== 77 || bytes[5] !== 48 ||
        bytes[6] !== 48 || bytes[7] !== 49) {
      throw new Error("not a TNLLM001 model");
    }
    var hidden = u32(dv, 8);
    var layers = u32(dv, 12);
    var heads = u32(dv, 16);
    var headDim = u32(dv, 20);
    var inter = u32(dv, 24);
    var vocab = u32(dv, 28);
    var maxPos = u32(dv, 32);
    var nt = u32(dv, 36);
    if (hidden !== HIDDEN || layers !== NLAYERS || heads !== NHEADS ||
        headDim !== HEAD_DIM || inter !== INTER || vocab !== VOCAB) {
      throw new Error("model architecture mismatch");
    }
    var off = 40;
    var isLocal = new Uint8Array(modelBuf, off, layers);
    off += layers;

    var tensors = {};
    for (var t = 0; t < nt; t++) {
      var nl = u32(dv, off);
      off += 4;
      var nameBytes = new Uint8Array(modelBuf, off, nl);
      var name = "";
      for (var z = 0; z < nl; z++) name += String.fromCharCode(nameBytes[z]);
      off += nl;
      var dtype = bytes[off++];
      var n = u32(dv, off);
      off += 4;
      var scale = dv.getFloat32(off, true);
      off += 4;
      tensors[name] = { dtype: dtype, n: n, scale: scale, off: off };
      off += dtype === 0 ? n : n * 4;
    }
    if (off > modelBuf.byteLength) throw new Error("truncated model");

    var i8 = new Int8Array(modelBuf);
    var f32 = new Float32Array(modelBuf);

    function i8t(name) {
      var t = tensors[name];
      return { off: t.off, scale: t.scale, n: t.n };
    }
    function f32t(name) {
      var t = tensors[name];
      return { off: t.off, n: t.n };
    }

    var Wte = i8t("transformer.wte.weight");
    var Wpe = i8t("transformer.wpe.weight");

    var layers_ = [];
    for (var li = 0; li < NLAYERS; li++) {
      var p = "transformer.h." + li + ".";
      layers_.push({
        local: isLocal[li] === 1,
        ln1w: f32t(p + "ln_1.weight"),
        ln1b: f32t(p + "ln_1.bias"),
        qw: i8t(p + "attn.attention.q_proj.weight"),
        kw: i8t(p + "attn.attention.k_proj.weight"),
        vw: i8t(p + "attn.attention.v_proj.weight"),
        ow: i8t(p + "attn.attention.out_proj.weight"),
        ob: f32t(p + "attn.attention.out_proj.bias"),
        ln2w: f32t(p + "ln_2.weight"),
        ln2b: f32t(p + "ln_2.bias"),
        fcw: i8t(p + "mlp.c_fc.weight"),
        fcb: f32t(p + "mlp.c_fc.bias"),
        cw: i8t(p + "mlp.c_proj.weight"),
        cb: f32t(p + "mlp.c_proj.bias")
      });
    }
    var lnfw = f32t("transformer.ln_f.weight");
    var lnfb = f32t("transformer.ln_f.bias");

    var kcache = new Float32Array(NLAYERS * MAXSEQ * NHEADS * HEAD_DIM);
    var vcache = new Float32Array(NLAYERS * MAXSEQ * NHEADS * HEAD_DIM);
    var x = new Float32Array(HIDDEN);
    var hn = new Float32Array(HIDDEN);
    var q = new Float32Array(HIDDEN);
    var k = new Float32Array(HIDDEN);
    var v = new Float32Array(HIDDEN);
    var attn = new Float32Array(HIDDEN);
    var tmp = new Float32Array(HIDDEN);
    var hidden = new Float32Array(INTER);
    var logits = new Float32Array(VOCAB);

    var seq = 0;
    var dbg = {};

    function layerNorm(inp, out, w, b, n) {
      var mean = 0;
      for (var i = 0; i < n; i++) mean += inp[i];
      mean /= n;
      var variance = 0;
      for (var j = 0; j < n; j++) {
        var d = inp[j] - mean;
        variance += d * d;
      }
      variance /= n;
      var r = 1 / Math.sqrt(variance + 1e-5);
      var wOff = w.off, bOff = b.off;
      for (var k = 0; k < n; k++)
        out[k] = (inp[k] - mean) * r * dv.getFloat32(wOff + 4 * k, true) +
                 dv.getFloat32(bOff + 4 * k, true);
    }

    function gelu(val) {
      return 0.5 * val * (1 + Math.tanh(0.7978845608028654 * (val + 0.044715 * val * val * val)));
    }

    function linearI8(w, bias, inp, out, outF, inF) {
      var scale = w.scale;
      var bOff = bias ? bias.off : 0;
      for (var o = 0; o < outF; o++) {
        var rowOff = w.off + o * inF;
        var sum = 0;
        var i = 0;
        for (; i + 3 < inF; i += 4) {
          sum += i8[rowOff + i] * inp[i] + i8[rowOff + i + 1] * inp[i + 1] +
                 i8[rowOff + i + 2] * inp[i + 2] + i8[rowOff + i + 3] * inp[i + 3];
        }
        for (; i < inF; i++) sum += i8[rowOff + i] * inp[i];
        out[o] = sum * scale + (bias ? dv.getFloat32(bOff + 4 * o, true) : 0);
      }
    }

    function embed(token) {
      var out = new Float32Array(HIDDEN);
      for (var h = 0; h < HIDDEN; h++)
        out[h] = i8[Wte.off + token * HIDDEN + h] * Wte.scale +
                 i8[Wpe.off + h] * Wpe.scale;
      return out;
    }

    function step(token) {
      if (seq >= MAXSEQ) return -1;
      if (token < 0 || token >= VOCAB) return -1;
      var pos = seq;

      var wteOff = Wte.off, wpeOff = Wpe.off;
      var wteScale = Wte.scale, wpeScale = Wpe.scale;
      for (var h = 0; h < HIDDEN; h++) {
        x[h] = i8[wteOff + token * HIDDEN + h] * wteScale +
               i8[wpeOff + pos * HIDDEN + h] * wpeScale;
      }

      for (var li = 0; li < NLAYERS; li++) {
        var L = layers_[li];
        layerNorm(x, hn, L.ln1w, L.ln1b, HIDDEN);
        if (li === 0) dbg.ln1 = Array.from(hn);
        linearI8(L.qw, null, hn, q, HIDDEN, HIDDEN);
        linearI8(L.kw, null, hn, k, HIDDEN, HIDDEN);
        linearI8(L.vw, null, hn, v, HIDDEN, HIDDEN);
        if (li === 0) dbg.v = Array.from(v);

        var cacheBase = (li * MAXSEQ + pos) * (NHEADS * HEAD_DIM);
        for (var c = 0; c < HIDDEN; c++) {
          kcache[cacheBase + c] = k[c];
          vcache[cacheBase + c] = v[c];
        }

        for (var head = 0; head < NHEADS; head++) {
          var qh = head * HEAD_DIM;
          var q0 = q[qh], q1 = q[qh + 1], q2 = q[qh + 2], q3 = q[qh + 3];
          var start = L.local ? (pos >= 256 ? pos - 255 : 0) : 0;
          var maxv = -1e30;
          for (var j = start; j <= pos; j++) {
            var kb = (li * MAXSEQ + j) * (NHEADS * HEAD_DIM) + qh;
            var s = kcache[kb] * q0 + kcache[kb + 1] * q1 +
                    kcache[kb + 2] * q2 + kcache[kb + 3] * q3;
            if (s > maxv) maxv = s;
          }
          var sum = 0, a0 = 0, a1 = 0, a2 = 0, a3 = 0;
          for (var jj = start; jj <= pos; jj++) {
            var kb2 = (li * MAXSEQ + jj) * (NHEADS * HEAD_DIM) + qh;
            var e = Math.exp(kcache[kb2] * q0 + kcache[kb2 + 1] * q1 +
                             kcache[kb2 + 2] * q2 + kcache[kb2 + 3] * q3 - maxv);
            sum += e;
            var vb = (li * MAXSEQ + jj) * (NHEADS * HEAD_DIM) + qh;
            a0 += e * vcache[vb];
            a1 += e * vcache[vb + 1];
            a2 += e * vcache[vb + 2];
            a3 += e * vcache[vb + 3];
          }
          var inv = 1 / sum;
          attn[qh] = a0 * inv;
          attn[qh + 1] = a1 * inv;
          attn[qh + 2] = a2 * inv;
          attn[qh + 3] = a3 * inv;
        }

        if (li === 0) dbg.attn = Array.from(attn);
        linearI8(L.ow, L.ob, attn, tmp, HIDDEN, HIDDEN);
        for (var xi = 0; xi < HIDDEN; xi++) x[xi] += tmp[xi];
        if (li === 0) dbg.attnX = Array.from(x);

        layerNorm(x, hn, L.ln2w, L.ln2b, HIDDEN);
        linearI8(L.fcw, L.fcb, hn, hidden, INTER, HIDDEN);
        for (var hi = 0; hi < INTER; hi++) hidden[hi] = gelu(hidden[hi]);
        linearI8(L.cw, L.cb, hidden, tmp, HIDDEN, INTER);
        for (var xi2 = 0; xi2 < HIDDEN; xi2++) x[xi2] += tmp[xi2];
        if (li === 0) dbg.mlpX = Array.from(x);
      }

      layerNorm(x, hn, lnfw, lnfb, HIDDEN);

      var maxLogit = -1e30;
      var best = 0;
      var wteOff2 = Wte.off, wteScale2 = Wte.scale;
      for (var tok = 0; tok < VOCAB; tok++) {
        var row = wteOff2 + tok * HIDDEN;
        var sum2 = 0;
        for (var hh = 0; hh < HIDDEN; hh++) sum2 += i8[row + hh] * hn[hh];
        var val = sum2 * wteScale2;
        logits[tok] = val;
        if (val > maxLogit) {
          maxLogit = val;
          best = tok;
        }
      }

      seq++;
      return best;
    }

    function argmax() {
      var best = 0;
      for (var i = 1; i < VOCAB; i++)
        if (logits[i] > logits[best]) best = i;
      return best;
    }

    function reset() {
      seq = 0;
    }

    return {
      step: step,
      argmax: argmax,
      reset: reset,
      logits: logits,
      getSeq: function () { return seq; },
      embed: embed,
      getX: function () { return Array.from(x); },
      getDebug: function () { return dbg; },
      getHn: function () { return Array.from(hn); },
      debugTensors: tensors,
      Wte: Wte,
      Wpe: Wpe,
      layers: layers_
    };
  }

  return { load: load };
})();

if (typeof module !== "undefined" && module.exports) module.exports = LLM;