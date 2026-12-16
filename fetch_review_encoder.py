"""Fetch the pinned public encoder for local reviewed-answer matching."""

import argparse
from pathlib import Path

from fetch_reader import fetch_checkpoint
from review_encoder import FILES, MODEL_ID, MODEL_REVISION


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("models/all-MiniLM-L6-v2"))
    args = parser.parse_args()
    fetch_checkpoint(args.output, MODEL_ID, MODEL_REVISION, FILES)
    print(args.output)


if __name__ == "__main__":
    main()
