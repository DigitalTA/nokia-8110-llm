// Tiny GPT-Neo inference engine for the Nokia 8110 4G (KaiOS 2.5, asm.js).
//
// Model: roneneldan/TinyStories-1M (GPT-Neo, 8 layers, hidden 64,
// 16 heads x 4, MLP 256, vocab 50257, tied embeddings), int8 weights.
//
// KaiOS 2.5 has no WebAssembly, so this is compiled to asm.js with
// Emscripten (-sWASM=0). The code is deliberately small and dependency-free.

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define NLAYERS 8
#define NHEADS 16
#define HEAD_DIM 4
#define HIDDEN 64
#define INTER 256
#define VOCAB 50257
#define MAXSEQ 256
#define WINDOW 256
#define MAXTENSORS 200

typedef struct {
  char name[96];
  int dtype;       /* 0 = int8, 1 = fp32 */
  int n;
  float scale;
  const void *data;
} Tensor;

static Tensor tensors[MAXTENSORS];
static int ntensors;

static Tensor *Wte, *Wpe;
static Tensor *ln1w[NLAYERS], *ln1b[NLAYERS];
static Tensor *qw[NLAYERS], *kw[NLAYERS], *vw[NLAYERS], *ow[NLAYERS], *ob[NLAYERS];
static Tensor *ln2w[NLAYERS], *ln2b[NLAYERS];
static Tensor *fcw[NLAYERS], *fcb[NLAYERS], *cw[NLAYERS], *cb[NLAYERS];
static Tensor *lnfw, *lnfb;
static unsigned char is_local[NLAYERS];

static float kcache[NLAYERS][MAXSEQ][NHEADS][HEAD_DIM];
static float vcache[NLAYERS][MAXSEQ][NHEADS][HEAD_DIM];
static float x[HIDDEN], hn[HIDDEN], q[HIDDEN], k[HIDDEN], v[HIDDEN];
static float attn[HIDDEN], tmp[HIDDEN], hidden[INTER];
static float logits[VOCAB];
static int seq;

static uint32_t rd_u32(const unsigned char **pp) {
  const unsigned char *p = *pp;
  uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
               ((uint32_t)p[3] << 24);
  *pp = p + 4;
  return v;
}

static float rd_f32(const unsigned char **pp) {
  uint32_t v = rd_u32(pp);
  float f;
  memcpy(&f, &v, sizeof(f));
  return f;
}

static Tensor *find(const char *name) {
  for (int i = 0; i < ntensors; i++)
    if (strcmp(tensors[i].name, name) == 0) return &tensors[i];
  return 0;
}

static int resolve_all(void) {
 #define R(name, ptr) ptr = find(name); if (!ptr) return 0;
  R("transformer.wte.weight", Wte)
  R("transformer.wpe.weight", Wpe)
  for (int i = 0; i < NLAYERS; i++) {
    char b[128];
    snprintf(b, sizeof(b), "transformer.h.%d.ln_1.weight", i); R(b, ln1w[i])
    snprintf(b, sizeof(b), "transformer.h.%d.ln_1.bias", i); R(b, ln1b[i])
    snprintf(b, sizeof(b), "transformer.h.%d.attn.attention.q_proj.weight", i); R(b, qw[i])
    snprintf(b, sizeof(b), "transformer.h.%d.attn.attention.k_proj.weight", i); R(b, kw[i])
    snprintf(b, sizeof(b), "transformer.h.%d.attn.attention.v_proj.weight", i); R(b, vw[i])
    snprintf(b, sizeof(b), "transformer.h.%d.attn.attention.out_proj.weight", i); R(b, ow[i])
    snprintf(b, sizeof(b), "transformer.h.%d.attn.attention.out_proj.bias", i); R(b, ob[i])
    snprintf(b, sizeof(b), "transformer.h.%d.ln_2.weight", i); R(b, ln2w[i])
    snprintf(b, sizeof(b), "transformer.h.%d.ln_2.bias", i); R(b, ln2b[i])
    snprintf(b, sizeof(b), "transformer.h.%d.mlp.c_fc.weight", i); R(b, fcw[i])
    snprintf(b, sizeof(b), "transformer.h.%d.mlp.c_fc.bias", i); R(b, fcb[i])
    snprintf(b, sizeof(b), "transformer.h.%d.mlp.c_proj.weight", i); R(b, cw[i])
    snprintf(b, sizeof(b), "transformer.h.%d.mlp.c_proj.bias", i); R(b, cb[i])
  }
  R("transformer.ln_f.weight", lnfw)
  R("transformer.ln_f.bias", lnfb)
  return 1;
#undef R
}

static int model_load(const unsigned char *buf, int n) {
  if (n < 8 + 8 + 8 + 4) return -1;
  if (memcmp(buf, "TNLLM001", 8) != 0) return -1;
  const unsigned char *p = buf + 8;
  uint32_t hidden = rd_u32(&p);
  uint32_t layers = rd_u32(&p);
  uint32_t heads = rd_u32(&p);
  uint32_t head_dim = rd_u32(&p);
  uint32_t inter = rd_u32(&p);
  uint32_t vocab = rd_u32(&p);
  uint32_t maxpos = rd_u32(&p);
  uint32_t nt = rd_u32(&p);
  if (hidden != HIDDEN || layers != NLAYERS || heads != NHEADS || head_dim != HEAD_DIM ||
      inter != INTER || vocab != VOCAB || nt > MAXTENSORS)
    return -1;
  if ((size_t)(p - buf) + (size_t)nt + NLAYERS > (size_t)n) return -1;
  for (uint32_t i = 0; i < layers; i++) is_local[i] = p[i];
  p += NLAYERS;

  ntensors = 0;
  for (uint32_t t = 0; t < nt; t++) {
    uint32_t nl = rd_u32(&p);
    if (nl >= sizeof(tensors[0].name) || (size_t)(p - buf) + nl + 9 > (size_t)n) return -1;
    memcpy(tensors[ntensors].name, p, nl);
    tensors[ntensors].name[nl] = 0;
    p += nl;
    tensors[ntensors].dtype = (int)*p++;
    tensors[ntensors].n = (int)rd_u32(&p);
    tensors[ntensors].scale = rd_f32(&p);
    if (tensors[ntensors].dtype == 0)
      tensors[ntensors].data = p;
    else
      tensors[ntensors].data = p;
    p += tensors[ntensors].dtype == 0 ? (size_t)tensors[ntensors].n
                                     : (size_t)tensors[ntensors].n * 4;
    ntensors++;
  }
  return resolve_all() ? 0 : -1;
}

int lm_begin(const unsigned char *buf, int n) {
  seq = 0;
  return model_load(buf, n);
}

static void layer_norm(const float *in, float *out, const float *w, const float *b, int n) {
  float mean = 0.0f;
  for (int i = 0; i < n; i++) mean += in[i];
  mean /= n;
  float var = 0.0f;
  for (int i = 0; i < n; i++) {
    float d = in[i] - mean;
    var += d * d;
  }
  var /= n;
  float r = 1.0f / sqrtf(var + 1e-5f);
  for (int i = 0; i < n; i++) out[i] = (in[i] - mean) * r * w[i] + b[i];
}

static inline float gelu(float x) {
  return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

static inline float dot4(const float *a, const float *b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

/* y = x * W^T + bias, W stored int8 row-major [out][in] with fp32 scale. */
static void linear_i8(const Tensor *w, const float *bias, const float *in, float *out, int out_f, int in_f) {
  const int8_t *data = (const int8_t *)w->data;
  for (int o = 0; o < out_f; o++) {
    const int8_t *row = data + (size_t)o * in_f;
    float sum = 0.0f;
    for (int i = 0; i < in_f; i++) sum += (float)row[i] * in[i];
    out[o] = sum * w->scale + (bias ? bias[o] : 0.0f);
  }
}

int lm_step(int token) {
  if (seq >= MAXSEQ) return -1;
  if (token < 0 || token >= VOCAB) return -1;

  const int8_t *wte = (const int8_t *)Wte->data;
  const int8_t *wpe = (const int8_t *)Wpe->data;
  float wte_scale = Wte->scale, wpe_scale = Wpe->scale;
  int pos = seq;

  for (int i = 0; i < HIDDEN; i++)
    x[i] = wte[token * HIDDEN + i] * wte_scale + wpe[pos * HIDDEN + i] * wpe_scale;

  for (int li = 0; li < NLAYERS; li++) {
    layer_norm(x, hn, ln1w[li]->data, ln1b[li]->data, HIDDEN);

    linear_i8(qw[li], 0, hn, q, HIDDEN, HIDDEN);
    linear_i8(kw[li], 0, hn, k, HIDDEN, HIDDEN);
    linear_i8(vw[li], 0, hn, v, HIDDEN, HIDDEN);

    for (int h = 0; h < NHEADS; h++) {
      for (int d = 0; d < HEAD_DIM; d++) {
        kcache[li][pos][h][d] = k[h * HEAD_DIM + d];
        vcache[li][pos][h][d] = v[h * HEAD_DIM + d];
      }
    }

    for (int h = 0; h < NHEADS; h++) {
      const float *qh = q + h * HEAD_DIM;
      int start = is_local[li] ? (pos >= WINDOW ? pos - WINDOW + 1 : 0) : 0;
      float maxv = -1e30f;
      for (int j = start; j <= pos; j++) {
        float s = dot4(qh, &kcache[li][j][h][0]);
        if (s > maxv) maxv = s;
      }
      float sum = 0.0f;
      float acc[HEAD_DIM] = {0, 0, 0, 0};
      for (int j = start; j <= pos; j++) {
        float e = expf(dot4(qh, &kcache[li][j][h][0]) - maxv);
        sum += e;
        const float *vv = &vcache[li][j][h][0];
        for (int d = 0; d < HEAD_DIM; d++) acc[d] += e * vv[d];
      }
      float inv = 1.0f / sum;
      for (int d = 0; d < HEAD_DIM; d++) attn[h * HEAD_DIM + d] = acc[d] * inv;
    }

    linear_i8(ow[li], ob[li]->data, attn, tmp, HIDDEN, HIDDEN);
    for (int i = 0; i < HIDDEN; i++) x[i] += tmp[i];

    layer_norm(x, hn, ln2w[li]->data, ln2b[li]->data, HIDDEN);
    linear_i8(fcw[li], fcb[li]->data, hn, hidden, INTER, HIDDEN);
    for (int i = 0; i < INTER; i++) hidden[i] = gelu(hidden[i]);
    linear_i8(cw[li], cb[li]->data, hidden, tmp, HIDDEN, INTER);
    for (int i = 0; i < HIDDEN; i++) x[i] += tmp[i];
  }

  layer_norm(x, hn, lnfw->data, lnfb->data, HIDDEN);
  for (int o = 0; o < VOCAB; o++) {
    const int8_t *row = wte + (size_t)o * HIDDEN;
    float sum = 0.0f;
    for (int h = 0; h < HIDDEN; h++) sum += (float)row[h] * hn[h];
    logits[o] = sum * wte_scale;
  }

  seq++;
  return 0;
}

float *lm_logits(void) { return logits; }

int lm_argmax(void) {
  int best = 0;
  for (int i = 1; i < VOCAB; i++)
    if (logits[i] > logits[best]) best = i;
  return best;
}

int lm_reset(void) {
  seq = 0;
  return 0;
}

int lm_seq(void) { return seq; }
float lm_logit0(void) { return logits[0]; }
float lm_wte_scale(void) { return Wte->scale; }
int lm_tensor_count(void) { return ntensors; }
float lm_debug_x0(void) { return x[0]; }
float lm_debug_hn0(void) { return hn[0]; }
float lm_debug_logit0(void) { return logits[0]; }
int8_t lm_wte_byte(int i) { return ((const int8_t *)Wte->data)[i]; }
float lm_embed0(int token) {
  const int8_t *wte = (const int8_t *)Wte->data;
  const int8_t *wpe = (const int8_t *)Wpe->data;
  return wte[token * HIDDEN] * Wte->scale + wpe[0 * HIDDEN] * Wpe->scale;
}