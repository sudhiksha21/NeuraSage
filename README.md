#  NeuraSage — Carbon-Aware Brain Tumor Detection

> 
NeuraSage is an AI-powered medical diagnostic platform that detects brain tumors from MRI scans while minimizing carbon emissions. It uses an adaptive dual-model architecture to intelligently route scans to either a lightweight or high-accuracy model — reducing unnecessary energy consumption without compromising diagnostic accuracy.

---

## Why NeuraSage?

Traditional AI diagnostic systems run every scan through the same heavy model regardless of complexity — wasting energy and producing avoidable carbon emissions. NeuraSage solves this by:

- Pre-screening each MRI for complexity before selecting a model
- Using a lightweight MobileNetV2 for simple scans (saves energy)
- Using ResNet18 only when the scan requires higher accuracy
- Tracking real-time carbon emissions per scan and comparing against traditional AI baselines

---

## Features

- **Adaptive Dual-Model Routing** — A complexity pre-screener CNN decides which model to use per scan
- **Tumor Classification** — Detects Glioma, Meningioma, Pituitary tumors, or No Tumor
- **Grad-CAM Explainability** — Heatmap overlay shows exactly where the AI detected the tumor
- **Carbon Tracking** — Real-time CO₂ emission per scan with comparison against traditional AI
- **Environmental Dashboard** — Live stats on carbon saved, trees equivalent, driving avoided
- **Find a Neurologist** — Locate nearby neurologists using OpenStreetMap (no API key needed)
- **Dark Mode** — Full dark/light theme support

---

## Project Structure

```
NeuraSage/
├── app.py                        # Flask backend — prediction, Grad-CAM, carbon tracking
├── complexity_cnn.pth            # Trained complexity pre-screener model
├── complexity_prescreener_cnn.py # Complexity CNN architecture
├── mobilenetv2.pth               # Trained MobileNetV2 model (lightweight)
├── mobilenetv2_train.py          # MobileNetV2 training script
├── resnet18.pth                  # Trained ResNet18 model (high accuracy)
├── resnet18_train.py             # ResNet18 training script
├── inference_pipeline.py         # Inference pipeline utility
├── requirements.txt              # Python dependencies
├── .env                          # Environment variables
├── venv/                         # Python virtual environment
├── Training/                     # Training dataset
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
├── Testing/                      # Testing dataset
└── NeuraSage-main/               # Frontend (Next.js)
    ├── public/
    │   └── neurasage.html        # Main frontend UI
    ├── app/
    ├── node_modules/
    └── package.json
```

---

## Getting Started

### Prerequisites

- Python 3.8+
- Node.js (for frontend)
- pip

### 1. Clone the repository

```bash
git clone https://github.com/your-repo/NeuraSage.git
cd NeuraSage
```

### 2. Set up Python virtual environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Flask backend

```bash
python app.py
```

The backend will start at `http://127.0.0.1:5000`

### 5. Open the frontend

Simply open `NeuraSage-main/public/neurasage.html` in your browser.

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check |
| `/predict` | POST | Upload MRI and get prediction + Grad-CAM |
| `/stats` | GET | Live carbon and scan statistics for dashboard |

### `/predict` Response

```json
{
  "prediction": "glioma",
  "confidence": 94.2,
  "complexity_score": 0.72,
  "model_used": "ResNet18",
  "severity": "High",
  "summary": "Glioma tumor detected with 94.2% confidence.",
  "explanation": "A glioma tumor-like region has been detected...",
  "gradcam_image": "<base64 encoded PNG>",
  "carbon_emission": "0.026 gCO₂e",
  "carbon_saved": "16.1%"
}
```

---

## Model Architecture

### Complexity Pre-Screener CNN
A lightweight 3-layer CNN that scores each MRI for complexity (0 to 1). Scores ≤ 0.5 route to MobileNetV2; scores > 0.5 route to ResNet18.

### MobileNetV2 (Lightweight Model)
- Carbon cost: **0.019 gCO₂e per scan**
- Used for: simple, low-complexity MRI scans
- Output: 4-class classification

### ResNet18 (High-Accuracy Model)
- Carbon cost: **0.026 gCO₂e per scan**
- Used for: complex, high-ambiguity MRI scans
- Output: 4-class classification

### Traditional AI Baseline
- Carbon cost: **0.031 gCO₂e per scan**
- NeuraSage saves up to **38% carbon** vs this baseline

---

## Carbon Impact

| Model | CO₂ per Scan | vs Traditional |
|-------|-------------|----------------|
| Traditional AI | 0.031 gCO₂e | Baseline |
| NeuraSage (MobileNetV2) | 0.019 gCO₂e | -38% |
| NeuraSage (ResNet18) | 0.026 gCO₂e | -16% |

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| ML Framework | PyTorch |
| Explainability | Grad-CAM (pytorch-grad-cam) |
| Backend | Flask + Flask-CORS |
| Frontend | HTML, CSS, JavaScript |
| Maps | OpenStreetMap + Nominatim + Overpass API |
| Dataset | Brain Tumor MRI Dataset (Kaggle) |

---

## Requirements

```
flask
flask-cors
torch
torchvision
pillow
numpy
pytorch-grad-cam
```

Install all with:
```bash
pip install -r requirements.txt
```

---

## Team

| Name |
|------|
| Purva Narkar |
| Akshita Raghavan |
| Sudhiksha Samudrala |

---

## License

Built for educational and hackathon purposes. © 2026 NeuraSage.
