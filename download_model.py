"""Download and verify SegFormer (MiT-B3) pretrained weights."""

import sys

import torch


def download():
    print("PyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print("BF16 supported:", torch.cuda.is_bf16_supported())

    try:
        from model import SolarSegFormer
    except ImportError as exc:
        print("Error: could not import model.py — install requirements first.")
        print(exc)
        sys.exit(1)

    print("\nDownloading SegFormer MiT-B3 pretrained weights from HuggingFace...")
    try:
        model = SolarSegFormer(backbone="mit-b3", pretrained=True)
        params = sum(p.numel() for p in model.parameters())
        print(f"Success! SegFormer MiT-B3 loaded ({params:,} parameters).")
    except Exception as exc:
        print(f"Download failed: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    download()
