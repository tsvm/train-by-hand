#!/usr/bin/env python3
"""Download the Depth Anything V2 Small quantized ONNX model.

Source: Hugging Face, onnx-community/depth-anything-v2-small
File:   onnx/model_quantized.onnx (about 26 MB)
Saved:  depth.onnx in the repository root (or --output path)

Nothing is downloaded until you confirm. Your videos are never
uploaded; this only fetches model weights.
"""
import argparse
import sys
import urllib.request
from pathlib import Path

URL = ("https://huggingface.co/onnx-community/depth-anything-v2-small"
       "/resolve/main/onnx/model_quantized.onnx")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="depth.onnx")
    ap.add_argument("--yes", action="store_true", help="skip confirmation")
    args = ap.parse_args()
    print(f"Source: {URL}")
    print("Size: about 26 MB. Saves to:", args.output)
    print("Your videos are not uploaded; only model weights download.")
    if not args.yes and input("Download? [y/N] ").strip().lower() != "y":
        print("Cancelled. Manual download instructions are in README.md.")
        return 1
    urllib.request.urlretrieve(URL, args.output)
    size = Path(args.output).stat().st_size / 1e6
    print(f"Saved {args.output} ({size:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
