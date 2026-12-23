"""Reproduce the local, immutable Qwen2.5 model snapshot without executing remote code."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from . import MODEL

REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
URL = f"https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/{REVISION}"
DIGEST = {
    "LICENSE": "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e",
    "config.json": "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
    "generation_config.json": "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    "model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
}


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        while data := f.read(4 << 20):
            h.update(data)
    return h.hexdigest()


def fetch():
    MODEL.mkdir(exist_ok=True)
    for filename, expected in DIGEST.items():
        dest = MODEL / filename
        if dest.exists():
            if digest(dest) != expected:
                raise ValueError(f"{dest} has unexpected contents. Preserving the existing file.")
        else:
            with NamedTemporaryFile(dir=MODEL, delete=False) as out:
                temp = Path(out.name)
                try:
                    with urlopen(f"{URL}/{filename}", timeout=90) as src:
                        while data := src.read(4 << 20):
                            out.write(data)
                    out.flush()
                    if digest(temp) != expected:
                        raise ValueError(f"{dest.name} integrity check failed")
                    temp.replace(dest)
                finally:
                    temp.unlink(missing_ok=True)
        print(f"SHA-256 OK  {filename}", flush=True)


if __name__ == "__main__":
    fetch()
