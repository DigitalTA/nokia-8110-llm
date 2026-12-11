#!/usr/bin/env python3
"""Export TinyStories-1M (GPT-Neo) to a compact int8 model file for the phone.

2-D weights are symmetric per-tensor int8 with a fp32 scale. 1-D params
(biases, layernorms) stay fp32. The embedding matrix is shared with the
unembedding (the HF model ties them), so only wte is stored.
"""
import json
import os
import struct
import urllib.request

import torch
from transformers import AutoModelForCausalLM

HF = "roneneldan/TinyStories-1M"
OUT = os.path.join(os.path.dirname(__file__), "..", "build", "model.bin")
TMP = os.path.join(os.path.dirname(__file__), "..", "build")


def download(name):
    url = f"https://huggingface.co/{HF}/resolve/main/{name}"
    dest = os.path.join(TMP, name)
    if not os.path.exists(dest):
        print("downloading", name)
        urllib.request.urlretrieve(url, dest)
    return dest


def main():
    print("loading model")
    model = AutoModelForCausalLM.from_pretrained(HF, dtype=torch.float32)
    sd = model.state_dict()
    tied = model.config.tie_word_embeddings
    print("tied embeddings:", tied, "params:", sum(v.numel() for v in sd.values()))

    # tokenizer assets, bundled with the app
    for f in ("vocab.json", "merges.txt"):
        download(f)

    tensors = []

    def add(name, t):
        assert t.ndim <= 2
        if t.ndim == 2:
            maxv = t.abs().max()
            scale = float(maxv / 127.0) if float(maxv) > 0 else 1.0
            q = torch.clamp(torch.round(t / scale), -127, 127).to(torch.int8)
            data = q.contiguous().numpy().tobytes()
            tensors.append((name, 0, t.numel(), scale, data))
        else:
            tensors.append((name, 1, t.numel(), 0.0, t.float().contiguous().numpy().tobytes()))

    add("transformer.wte.weight", sd["transformer.wte.weight"])
    add("transformer.wpe.weight", sd["transformer.wpe.weight"])
    for i in range(8):
        p = f"transformer.h.{i}"
        add(f"{p}.ln_1.weight", sd[f"{p}.ln_1.weight"])
        add(f"{p}.ln_1.bias", sd[f"{p}.ln_1.bias"])
        add(f"{p}.attn.attention.q_proj.weight", sd[f"{p}.attn.attention.q_proj.weight"])
        add(f"{p}.attn.attention.k_proj.weight", sd[f"{p}.attn.attention.k_proj.weight"])
        add(f"{p}.attn.attention.v_proj.weight", sd[f"{p}.attn.attention.v_proj.weight"])
        add(f"{p}.attn.attention.out_proj.weight", sd[f"{p}.attn.attention.out_proj.weight"])
        add(f"{p}.attn.attention.out_proj.bias", sd[f"{p}.attn.attention.out_proj.bias"])
        add(f"{p}.ln_2.weight", sd[f"{p}.ln_2.weight"])
        add(f"{p}.ln_2.bias", sd[f"{p}.ln_2.bias"])
        add(f"{p}.mlp.c_fc.weight", sd[f"{p}.mlp.c_fc.weight"])
        add(f"{p}.mlp.c_fc.bias", sd[f"{p}.mlp.c_fc.bias"])
        add(f"{p}.mlp.c_proj.weight", sd[f"{p}.mlp.c_proj.weight"])
        add(f"{p}.mlp.c_proj.bias", sd[f"{p}.mlp.c_proj.bias"])
    add("transformer.ln_f.weight", sd["transformer.ln_f.weight"])
    add("transformer.ln_f.bias", sd["transformer.ln_f.bias"])

    if not tied:
        add("lm_head.weight", sd["lm_head.weight"])

    # attention types: alternating global/local from the config
    attn = model.config.attention_layers
    assert len(attn) == 8 and all(a in ("global", "local") for a in attn)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "wb") as f:
        f.write(b"TNLLM001")
        f.write(struct.pack("<8I", 64, 8, 16, 4, 256, 50257, 2048, len(tensors)))
        f.write(bytes(1 if a == "local" else 0 for a in attn))
        for name, dtype, n, scale, data in tensors:
            nb = name.encode()
            f.write(struct.pack("<I", len(nb)))
            f.write(nb)
            f.write(struct.pack("<B", dtype))
            f.write(struct.pack("<I", n))
            f.write(struct.pack("<f", scale))
            f.write(data)

    print("wrote", OUT, os.path.getsize(OUT), "bytes,", len(tensors), "tensors")


if __name__ == "__main__":
    main()