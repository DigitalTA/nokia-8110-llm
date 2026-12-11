#!/usr/bin/env python3
"""Rebuild dist/llm.gaiamobile.org.zip from app/."""

from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app"
OUT = ROOT / "dist" / "llm.gaiamobile.org.zip"

FILES = [
    "manifest.webapp",
    "index.html",
    "main.js",
    "js/engine.js",
    "js/tokenizer.js",
    "model.bin",
    "vocab.json",
    "merges.txt",
    "icon.png",
]


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in FILES:
            path = APP / name
            if not path.is_file():
                raise SystemExit(f"missing required file: {path}")
            zf.write(path, arcname=name)
    print(OUT)


if __name__ == "__main__":
    main()