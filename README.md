# Tiny Stories on a Nokia 8110 4G

A toy attempt to run a small local LLM on the “banana phone” — the Nokia 8110 4G
(TA-1048), running KaiOS 2.5.1. It is not remotely practical; it was built to
see whether it could be done, and for a dumb/funny YouTube video.

## What's here

- `app/` — the KaiOS web app: a pure-JS inference engine, tokenizer, and a
  TinyStories-1M int8 model, plus four prompt buttons.
- `src/` — the model exporter and a small C reference inference loop.
- `build/` — exported model/tokenizer assets and experimental WASM/Emscripten
  builds from the earlier approach.
- `dist/llm.gaiamobile.org.zip` — ready-to-install packaged app.
- `scripts/package_app.py` — rebuilds that zip from `app/`.

## The model and its limits

TinyStories-1M, quantized to int8 and exported as a compact binary. The phone
build uses about 3.7 MB of weights. Inference is plain JavaScript over typed
arrays, greedy decoding, and a 45-token generation cap. It produces short,
simple stories; it also loops and repeats. It is a story toy, not a chatbot,
and not a serious embedded-LLM project.

## The phone

Nokia 8110 4G: Snapdragon 205 dual-core ~1.1 GHz, 512 MB RAM, KaiOS 2.5.1.
KaiOS 2.5 does not give a reliable WebAssembly/asm.js path, so the app uses
plain JavaScript instead of an Emscripten build. The app was sideloaded as a
packaged KaiOS app and launched on the device.

This particular phone was jailbroken with Gerda. I don't know whether a stock
8110 4G would run it — it might — but I have no particular interest in
checking.

Controls: `1`–`4` choose a prompt directly; Enter generates. The model runs
fully on the phone; no cloud call.

## Installing

See [INSTALL.md](INSTALL.md) for the manual ADB install used on a jailbroken
KaiOS 2.5 phone (this one was jailbroken with Gerda). It is not a normal
store install, and a stock phone may not be able to run it.

## How it got here

- Tried Emscripten/WebAssembly first; KaiOS 2.5 doesn't provide a usable path,
  so the engine was rewritten in plain JS.
- The first tokenizer used modern JS syntax that the phone's Gecko rejected; it
  was rewritten in ES5.
- The first sideload pointed at the wrong app directory in the local webapp
  registry; that path was fixed and the device rebooted.
- The model, tokenizer, and engine were checked against a desktop Node build
  and a C reference implementation before the phone build.

The phone was connected over ADB with root access for the sideload. This
project is what Hermes Agent came up with when asked whether an LLM could run
on the newer iteration of the Nokia banana phone. It was a test project that
nobody is likely to use; the repo is mainly archival.