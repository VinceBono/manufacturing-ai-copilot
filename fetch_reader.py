"""Fetch only the pinned public reader files and verify their checksums."""

import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

from extractive_qa import MODEL_ID, MODEL_REVISION, REFERENCE_WEIGHTS_SHA256

FILES = {
    "config.json": "688d980e03e028843d378fb3bf9919dc4b677b24e2a6ef37c97815d5c056151b",
    "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    "tokenizer_config.json": "c95bd2738add69376f7b8dea64d917128f949f174daa48910c5d8bf87bad36e2",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "model.safetensors": REFERENCE_WEIGHTS_SHA256,
}


def checksum(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fetch_checkpoint(output: Path, model_id: str, revision: str, files: dict[str, str]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for name, expected in files.items():
        target = output / name
        if target.exists():
            if checksum(target) != expected:
                raise ValueError(
                    f"{target} differs from the pinned checkpoint. Use a fresh directory."
                )
            continue
        url = f"https://huggingface.co/{model_id}/resolve/{revision}/{name}"
        with tempfile.TemporaryDirectory(dir=output) as temporary:
            staged = Path(temporary) / name
            with urlopen(url, timeout=30) as incoming, staged.open("wb") as outgoing:
                shutil.copyfileobj(incoming, outgoing)
            if checksum(staged) != expected:
                raise ValueError(f"Checksum mismatch for {name}.")
            staged.replace(target)


def fetch(output: Path) -> None:
    fetch_checkpoint(output, MODEL_ID, MODEL_REVISION, FILES)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("models/minilm-squad2"))
    args = parser.parse_args()
    fetch(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
