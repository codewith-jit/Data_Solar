# Solar Panel Segmentation — Deployment Guide

## What's in the package

| Item | Description |
|---|---|
| `solar_env.tar.gz` | Full conda environment (Python + PyTorch CUDA + all deps) |
| `solar_env/` | ← created after you unpack `solar_env.tar.gz` |
| `best_segformer.pth` | Trained SegFormer-B3 model weights |
| `inference.py` + `model.py` etc. | Inference pipeline source code |
| `run_inference.bat` | One-click launcher (Windows) |
| `hf_cache/` | HuggingFace model config cache (offline use) |

---

## Step 1 — Copy files to target PC

Upload to Google Drive and download on the target PC:
- `solar_env.tar.gz`
- The entire project folder (`Data_Solar/`)

Place everything under one folder, e.g.:
```
C:\SolarSeg\
  ├── solar_env.tar.gz
  ├── inference.py
  ├── model.py
  ├── postprocess.py
  ├── thresholding.py
  ├── best_segformer.pth
  ├── run_inference.bat
  └── hf_cache\          ← copy from C:\Users\<you>\.cache\huggingface\
```

---

## Step 2 — Unpack the conda environment

Open **PowerShell** or **Command Prompt** in the project folder:

```powershell
# Create the target env folder
mkdir solar_env

# Extract (requires tar — built into Windows 10/11)
tar -xzf solar_env.tar.gz -C solar_env

# Unpack and fix paths (one-time step, takes ~1-2 min)
solar_env\Scripts\activate.bat
conda-unpack
```

> **If `tar` is not available**, install 7-Zip and run:
> `7z x solar_env.tar.gz && 7z x solar_env.tar -o solar_env`

---

## Step 3 — Copy HuggingFace cache

```powershell
# On THIS PC, the HF cache is at:
#   C:\Users\Jitaditya\.cache\huggingface\

# Copy the entire folder to the same path on the target PC:
#   C:\Users\<username>\.cache\huggingface\
```

> This avoids any internet lookup when the model config loads.

---

## Step 4 — Run inference

### Option A — Double-click (simplest)
1. Open the project folder in Explorer
2. Double-click **`run_inference.bat`**
3. Pass the scene folder name when prompted

### Option B — Command line
```powershell
# Activate env
solar_env\Scripts\activate.bat

# Set offline flags
$env:TRANSFORMERS_OFFLINE = "1"
$env:HF_HUB_OFFLINE = "1"

# Run inference (pass scene folder name)
python inference.py C2CMX051926PS044378_0201_051926_02112025NTR_001_DQ_ort.tif.aux

# OR pass a direct .tif image path
python inference.py --image "D:\Scenes\my_scene.tif" --output "D:\Scenes\result.tif"
```

### Option C — Full CLI reference
```
python inference.py [folder]
                    [--folder FOLDER]
                    [--image IMAGE]
                    [--model best_segformer.pth]
                    [--output result.tif]
                    [--stride 384]        # increase for speed, decrease for accuracy
                    [--no-tta]            # disable test-time augmentation (2x faster)
                    [--no-crf]            # disable CRF boundary refinement (faster)
```

---

## GPU Notes (Quadro P1000)

| Item | Detail |
|---|---|
| VRAM required | ~1.1 GB peak (fits in 4 GB) |
| AMP dtype | float16 (automatic, bfloat16 not supported on Pascal) |
| CUDA compute | sm_61 — fully supported |
| Expected time | **3–5 min** per large scene (11k×20k px) |

---

## Troubleshooting

| Error | Fix |
|---|---|
| `ConnectionError` / `requests.exceptions.` | Set `TRANSFORMERS_OFFLINE=1` (already in `run_inference.bat`) |
| `CUDA not available` | Install NVIDIA driver ≥ 527. Check: `nvidia-smi` |
| `CUDA out of memory` | Close other GPU apps. Reduce stride: `--stride 512` is fine too |
| `FileNotFoundError: best_segformer.pth` | Make sure `.pth` file is in same folder as `inference.py` |
| conda-unpack fails | Re-extract `solar_env.tar.gz` cleanly to an empty folder |
