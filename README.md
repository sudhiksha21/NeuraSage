# NeuraSage — Carbon-Aware Brain Tumor Detection

> Adaptive Dual-Model MRI Intelligence that is accurate, sustainable, and explainable.

---

## Overview

NeuraSage is a carbon-aware medical AI platform designed for brain tumor detection from MRI scans. It introduces an intelligent pre-screening mechanism that selects the most appropriate AI model based on scan complexity — reducing unnecessary carbon emissions without sacrificing diagnostic accuracy. Results are presented in plain language alongside Grad-CAM visual explanations, making them accessible to both clinicians and patients.

---

## Features

- **Adaptive Dual-Model Inference** — A lightweight 3-layer CNN pre-screener evaluates each MRI and routes it to either MobileNetV2 (low complexity) or ResNet18 (high complexity)
- **Grad-CAM Explainability** — Heatmap overlays highlight the exact region the AI focused on, color-coded for instant understanding
- **Real-Time Carbon Tracking** — CodeCarbon wraps every inference and measures actual GPU/CPU energy consumption, converting it to CO₂ using India's grid intensity (0.82 kg/kWh)
- **Plain English Diagnosis** — Results are presented without medical jargon so patients can understand their scan immediately
- **ESG Audit Log** — Every scan is automatically logged to `results.csv` with timestamp, model used, carbon cost, and percentage saved
- **Live Carbon Dashboard** — Real-time comparison of NeuraSage vs traditional AI carbon emissions, updated every 5 seconds
- **Nearby Neurologist Finder** — Patients can locate the nearest hospitals and neurology specialists directly from the results page using the Google Maps Places API

---

## Tech Stack

### Frontend
- Next.js 14 (App Router)
- Tailwind CSS v4
- Vanilla HTML/CSS/JS (production UI served from `/public`)
- Google Maps JavaScript API + Places API

### Backend
- Python / Flask
- PyTorch (ResNet18, MobileNetV2)
- CodeCarbon
- OpenCV (Grad-CAM overlay generation)
- NVIDIA-SMI (GPU power monitoring)

### Dataset
- Brain Tumor MRI Dataset (Kaggle)
- 4 Classes: Glioma, Meningioma, Pituitary, No Tumor
- 7,000+ images, JPG format

---

## Project Structure

```
neurasage/
├── app/
│   ├── page.tsx               # Entry point — redirects to HTML UI
│   ├── layout.tsx             # Root layout with theme provider
│   ├── globals.css            # Tailwind base styles
│   └── components/
│       └── Navbar.tsx         # Navigation component
├── public/
│   └── neurasage.html         # Full production UI (SPA)
├── package.json
└── README.md
```

---

## Getting Started

### Prerequisites
- Node.js 18+
- npm

### Installation

```bash
git clone https://github.com/yourusername/neurasage.git
cd neurasage
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000) in your browser.

### Connecting the Backend

In `public/neurasage.html`, find and replace the API endpoint:

```js
const res = await fetch('http://YOUR_TEAMMATE_IP:5000/predict', {
```

Replace `YOUR_TEAMMATE_IP` with your backend teammate's local IP address. Both devices must be on the same network.

---

## API Reference

### POST `/predict`

Accepts a multipart form upload of an MRI image and returns a JSON response.

**Request**
```
Content-Type: multipart/form-data
Body: file (JPG or PNG)
```

**Response**
```json
{
  "prediction": "Glioma Detected",
  "confidence": 0.94,
  "severity": "High",
  "explanation": "A tumor was detected in the brain's support cells...",
  "gradcam_image": "<base64 encoded PNG>",
  "energy_used": "0.002 kWh",
  "carbon_emission": "0.0008 kg CO2",
  "carbon_saved": "38%",
  "model_used": "MobileNetV2 — Green Mode"
}
```

---

## Nearby Neurologist Finder

After receiving a diagnosis, patients can use the built-in hospital locator to find the nearest neurology specialists.

### How It Works

1. Patient clicks **Find Nearest Hospital** on the results page
2. Browser requests location access via `navigator.geolocation`
3. Coordinates are sent to the **Google Places Nearby Search API** with type `hospital`
4. Results are displayed as pins on an embedded Google Map
5. Each result shows the hospital name, distance, and a direct link to Google Maps navigation

### Setup

1. Go to [Google Cloud Console](https://console.cloud.google.com)
2. Create a new project and enable:
   - Maps JavaScript API
   - Places API
3. Generate an API key under **Credentials**
4. Add the key to `neurasage.html`:

```js
const MAPS_API_KEY = 'YOUR_GOOGLE_MAPS_API_KEY';
```

Google provides **$200 free credit per month**, which is sufficient for development and demo use.

---

## Carbon Methodology

NeuraSage measures real energy consumption during every inference using CodeCarbon and NVIDIA-SMI.

```
Carbon (kg CO₂) = GPU Watts × Inference Time ÷ 1000 × 0.82
```

- `0.82 kg CO₂/kWh` — India electricity grid carbon intensity
- Measurement is per-inference, not estimated
- Logged automatically to `results.csv` for ESG reporting

**Benchmark Results**

| Model | CO₂ per Scan | Use Case |
|---|---|---|
| Traditional AI | ~0.031g | Baseline |
| NeuraSage (ResNet18) | ~0.025g | Complex scans |
| NeuraSage (MobileNetV2) | ~0.019g | Simple scans |
| **Average Saving** | **38%** | vs Baseline |

---

## SDG Alignment

- **SDG 3** — Good Health and Well-Being
- **SDG 9** — Industry, Innovation and Sustainable Infrastructure
- **SDG 12** — Responsible Consumption and Production
- **SDG 13** — Climate Action

---

## Team

| Name |
|---|
| Purva Narkar |
| Akshita Raghavan |
| Sudhiksha Samudrala |

We are passionate about building sustainable AI solutions that improve healthcare accessibility while reducing environmental impact. NeuraSage represents our commitment to responsible innovation — combining medical accuracy, carbon awareness, and explainable intelligence to create a better future for diagnostic AI.

---

## Deployment

This project is deployed on Vercel. To redeploy after changes:

```bash
git add .
git commit -m "your message"
git push
```

Vercel auto-deploys on every push to `main`.

---

## License

Built for educational and research purposes. © 2025 NeuraSage.
