# PolypVision AI

**PolypVision: An Intelligent Deep Learning Framework for Colorectal Polyp Segmentation Using Pixel-Wise Modulated Dice Loss**

PolypVision AI is an academic healthcare application built around a single **U-Net** segmentation model trained on **Kvasir-SEG** using **Pixel-Wise Modulated Dice Loss (PM Dice)**. It pairs a **React + TypeScript + Vite + Tailwind CSS** workspace with a **FastAPI + PyTorch + OpenCV + SQLite** backend.

> **Academic Research Disclaimer:** PolypVision AI is an academic research prototype intended solely for research and educational demonstration on colorectal polyp segmentation. It is not a certified medical device and must never be used to diagnose cancer or replace a qualified medical professional.

---

## Application Workflow & Sections

Main workflow: **Upload Colonoscopy Image → Run AI Analysis → Generate Segmentation → Visualize Results → Export Report**

1. **Image Analysis** *(default)*: Upload a colonoscopy image (and optionally a ground-truth mask for verification), run segmentation with `models/best_model.pth`, inspect five aligned outputs at original resolution (**Original Image**, **Predicted Mask**, **Segmentation Overlay**, **Pixel-Probability Heatmap 0–1**, and **Polyp Boundary**), adjust overlay/heatmap opacity, zoom/pan images, download individual PNGs, and export a PDF report. Dice/IoU/Precision/Recall are computed only when a ground-truth mask is supplied.
2. **Image Library**: Browse previously analysed images and saved results (`Original`, `Mask`, `Overlay`, `Heatmap`, `Boundary`), download saved PDF reports, and delete entries.
3. **Model Management**: Inspect the trained **U-Net + PM Dice** checkpoint (`models/best_model.pth`), configure training hyperparameters (epochs, batch size, learning rate, random seed, optional resume from best checkpoint), start/stop training, and monitor live **Training Loss** and **Validation Dice** curves.
4. **Performance**: Run and inspect verified evaluation on the held-out unseen **150-image test split** (**Dice**, **IoU**, **Precision**, **Recall** mean ± standard deviation), browse the Dice distribution and per-image table, and export results as CSV.

---

## Core Model & Verified Test Results

- **Architecture:** 4-stage U-Net (`base_channels=32`, bilinear upsampling, `dropout_rate=0.15`, `3,350,273` trainable parameters, `256×256` input resolution)
- **Loss Function:** Pixel-Wise Modulated Dice Loss (`pm_dice`, $\gamma_{\text{fg}} = 1.0, \gamma_{\text{bg}} = 1.0, \epsilon = 10^{-4}$) based on Hosseini (2026), IEEE Access (`10.1109/ACCESS.2026.3683817`)
- **Dataset:** Kvasir-SEG (`1,000` valid image–mask pairs; fixed seed `42` split into `700` train / `150` validation / `150` test)
- **Best Validation Dice (`unet_pm_dice_final`):** `0.5743` (`val_iou = 0.4528`)
- **Held-Out Test Split (`n = 150` unseen images):**
  - **Dice:** `0.5462 ± 0.3073`
  - **IoU:** `0.4353 ± 0.2858`
  - **Precision:** `0.6081 ± 0.3372`
  - **Recall:** `0.6524 ± 0.3534`

---

## Quick Start on Any Windows Laptop

Prerequisites: **Python 3.10+**, **Node.js 18+**, and **Git**.

```powershell
git clone https://github.com/Rajeshstark2/PolypVision.git
cd PolypVision

# Single command: installs Python & Node packages, downloads/prepares Kvasir-SEG,
# verifies (or trains if missing) the U-Net + PM Dice checkpoint, and starts the app
.\scripts\start_local.ps1
```

Optional flags:
```powershell
.\scripts\start_local.ps1 -InstallDeps   # Force reinstall Python & npm dependencies
.\scripts\start_local.ps1 -Train -Epochs 6  # Continue training from models/best_model.pth before launch
```

Or launch manually in separate terminals:

```cmd
setup.bat
run_backend.bat
run_frontend.bat
```

Once running, open **http://127.0.0.1:5173** in your browser.

---

## CLI & Verification Commands

```powershell
# Validate dataset pairs and splits
python scripts/validate_dataset.py

# Train or resume U-Net + PM Dice
$env:KMP_DUPLICATE_LIB_OK="TRUE"
python -m src.training.train --loss pm_dice --epochs 6 --batch-size 8 --lr 0.0005 --base-channels 32 --resume models/best_model.pth --name unet_pm_dice_final

# Evaluate on the held-out test split
python -m src.training.evaluate --checkpoint models/best_model.pth --split test

# Run unit & API integration tests
pytest tests/ -v
```

---

## References

1. **Dataset:** Jha, D. et al. (2020). *Kvasir-SEG: A Segmented Polyp Dataset*. MultiMedia Modeling, pp. 451–462. https://doi.org/10.1007/978-3-030-37734-2_37
2. **Base Paper:** Hosseini, S. M. (2026). *Pixel-Wise Modulated Dice Loss for Medical Image Segmentation*. IEEE Access. https://doi.org/10.1109/ACCESS.2026.3683817 (Preprint: https://arxiv.org/abs/2506.15744)
