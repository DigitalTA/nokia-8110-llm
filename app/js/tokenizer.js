// Minimal GPT-2 BPE tokenizer (vocab + merges), enough for the phone app.
// Text is ASCII/whitespace based; non-ASCII is byte-packed through the
// vocab's single-byte tokens when possible.
// ES5: KaiOS 2.5's Gecko rejects let/const in some places.
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.GPT2BPE = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  var vocab = null;
  var idToToken = null;
  var mergeRank = null;

  function load(vocabObj, mergesText) {
    vocab = vocabObj;
    idToToken = new Array(vocabObj.length);
    for (var tok in vocabObj) idToToken[vocabObj[tok]] = tok;
    mergeRank = new Map();
    var lines = mergesText.split("\n");
    for (var i = 0; i < lines.length; i++) {
      var line = lines[i];
      if (!line) continue;
      // merges file has two token strings separated by a space; tokens
      // themselves can contain spaces only as the byte-level marker, so
      // split on the first space is not safe. The file format is "a b"
      // where a/b never contain literal spaces, so split is fine.
      var sp = line.indexOf(" ");
      if (sp < 0) continue;
      var a = line.slice(0, sp);
      var b = line.slice(sp + 1);
      mergeRank.set(a + "\u0000" + b, i);
    }
  }

  function encode(text) {
    // GPT-2 uses a visible marker for spaces/newlines before BPE.
    var s = text.replace(/ /g, "\u0120").replace(/\n/g, "\u010A");
    var tokens = Array.from(s);
    // If a character has no single-token entry, refuse rather than
    // silently emitting the wrong bytes; the app's prompts are ASCII.
    var bad = null;
    for (var i = 0; i < tokens.length; i++) {
      if (!(tokens[i] in vocab)) {
        bad = tokens[i];
        break;
      }
    }
    if (bad !== null) {
      throw new Error("character not supported by this build: " + bad);
    }
    // BPE: repeatedly merge the highest-priority adjacent pair.
    while (tokens.length > 1) {
      var bestRank = Infinity;
      var bestPos = -1;
      for (var j = 0; j < tokens.length - 1; j++) {
        var rank = mergeRank.get(tokens[j] + "\u0000" + tokens[j + 1]);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestPos = j;
        }
      }
      if (bestPos < 0) break;
      var merged = tokens[bestPos] + tokens[bestPos + 1];
      var next = new Array(tokens.length - 1);
      var k = 0;
      for (var i2 = 0; i2 < tokens.length; i2++) {
        if (i2 === bestPos) {
          next[k++] = merged;
          i2++;
        } else {
          next[k++] = tokens[i2];
        }
      }
      tokens = next;
    }
    var ids = new Array(tokens.length);
    for (var i3 = 0; i3 < tokens.length; i3++) {
      var id = vocab[tokens[i3]];
      if (id === undefined) throw new Error("token not in vocab: " + tokens[i3]);
      ids[i3] = id;
    }
    return ids;
  }

  function decode(ids) {
    var s = "";
    for (var i = 0; i < ids.length; i++) {
      var t = idToToken[ids[i]];
      if (t === undefined) throw new Error("bad id " + ids[i]);
      s += t;
    }
    return s.replace(/\u0120/g, " ").replace(/\u010A/g, "\n");
  }

  return { load: load, encode: encode, decode: decode };
});