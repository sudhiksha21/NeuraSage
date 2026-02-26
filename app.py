from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import traceback
import os
import numpy as np
import base64
from io import BytesIO

# Grad-CAM imports
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# -------------------------------
# APP CONFIG
# -------------------------------
app = Flask(__name__)
CORS(app)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']
THRESHOLD = 0.5

# -------------------------------
# LIVE STATS TRACKER
# -------------------------------
stats = {
    "total_scans": 0,
    "mobilenet_count": 0,
    "resnet_count": 0,
    "total_carbon_neurasage": 0.0,
    "total_carbon_traditional": 0.0,
}

CARBON_MOBILENET   = 0.019   # gCO2e per scan (lightweight)
CARBON_RESNET      = 0.026   # gCO2e per scan (heavy)
CARBON_TRADITIONAL = 0.031   # gCO2e per scan (baseline)


# -------------------------------
# IMAGE TRANSFORM (MUST MATCH TRAINING)
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])


# -------------------------------
# COMPLEXITY MODEL
# -------------------------------
class ComplexityCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# -------------------------------
# LOAD MODELS SAFELY
# -------------------------------
print("Loading models...")

try:
    complexity_model = ComplexityCNN().to(DEVICE)
    complexity_model.load_state_dict(
        torch.load("complexity_cnn.pth", map_location=DEVICE)
    )
    complexity_model.eval()

    mobilenet = models.mobilenet_v2(weights=None)
    mobilenet.classifier[1] = nn.Linear(mobilenet.last_channel, 4)
    mobilenet.load_state_dict(
        torch.load("mobilenetv2.pth", map_location=DEVICE)
    )
    mobilenet.to(DEVICE)
    mobilenet.eval()

    resnet = models.resnet18(weights=None)
    resnet.fc = nn.Linear(resnet.fc.in_features, 4)
    resnet.load_state_dict(
        torch.load("resnet18.pth", map_location=DEVICE)
    )
    resnet.to(DEVICE)
    resnet.eval()

    print("Models loaded successfully.")

except Exception as e:
    print("MODEL LOADING ERROR:")
    traceback.print_exc()
    raise e


# -------------------------------
# GRAD-CAM FUNCTION
# -------------------------------
def generate_gradcam(model, image_tensor, predicted_class, model_name):
    try:
        if model_name == "MobileNetV2":
            target_layers = [model.features[-1]]
        else:
            target_layers = [model.layer4[-1]]

        img_np = image_tensor.squeeze().permute(1, 2, 0).cpu().numpy()
        img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min())
        img_np = np.float32(img_np)

        cam = GradCAM(model=model, target_layers=target_layers)
        targets = [ClassifierOutputTarget(predicted_class)]
        grayscale_cam = cam(input_tensor=image_tensor, targets=targets)
        grayscale_cam = grayscale_cam[0]

        visualization = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)

        pil_img = Image.fromarray(visualization)
        buffer = BytesIO()
        pil_img.save(buffer, format="PNG")
        buffer.seek(0)
        img_base64 = base64.b64encode(buffer.read()).decode('utf-8')

        return img_base64

    except Exception as e:
        print("Grad-CAM error:", e)
        traceback.print_exc()
        return None


# -------------------------------
# HEALTH CHECK
# -------------------------------
@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "NeuraSage backend running"})


# -------------------------------
# STATS ROUTE (for dashboard)
# -------------------------------
@app.route("/stats", methods=["GET"])
def get_stats():
    total = stats["total_scans"]
    mobilenet_count = stats["mobilenet_count"]
    resnet_count = stats["resnet_count"]

    mobilenet_pct = round((mobilenet_count / total * 100), 1) if total > 0 else 0
    resnet_pct    = round((resnet_count / total * 100), 1)    if total > 0 else 0

    total_carbon_ns   = round(stats["total_carbon_neurasage"], 4)
    total_carbon_trad = round(stats["total_carbon_traditional"], 4)
    carbon_saved_total = round(total_carbon_trad - total_carbon_ns, 4)
    carbon_saved_pct   = round((carbon_saved_total / total_carbon_trad * 100), 1) if total_carbon_trad > 0 else 0

    avg_carbon_ns = round(stats["total_carbon_neurasage"] / total, 4) if total > 0 else 0.019

    # 1 tree absorbs ~21.77g CO2/day, 1km driving = ~0.21g CO2
    trees_saved      = round(carbon_saved_total / 21.77, 3) if carbon_saved_total > 0 else 0
    driving_avoided  = round(carbon_saved_total / 0.21, 3)  if carbon_saved_total > 0 else 0

    return jsonify({
        "total_scans":            total,
        "mobilenet_count":        mobilenet_count,
        "resnet_count":           resnet_count,
        "mobilenet_pct":          mobilenet_pct,
        "resnet_pct":             resnet_pct,
        "avg_carbon_neurasage":   avg_carbon_ns,
        "avg_carbon_traditional": CARBON_TRADITIONAL,
        "total_carbon_saved":     carbon_saved_total,
        "carbon_saved_pct":       carbon_saved_pct,
        "trees_saved":            trees_saved,
        "driving_avoided_km":     driving_avoided,
    })


# -------------------------------
# PREDICTION ROUTE
# -------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        file = request.files["file"]

        image = Image.open(file).convert("RGB")
        image_tensor = transform(image).unsqueeze(0).to(DEVICE)

        # -------- Complexity Routing --------
        with torch.no_grad():
            complexity_score = torch.sigmoid(
                complexity_model(image_tensor)
            ).item()

        if complexity_score <= THRESHOLD:
            classifier = mobilenet
            model_used = "MobileNetV2"
            carbon_this_scan = CARBON_MOBILENET
        else:
            classifier = resnet
            model_used = "ResNet18"
            carbon_this_scan = CARBON_RESNET

        # -------- Update Live Stats --------
        stats["total_scans"] += 1
        stats["total_carbon_neurasage"]   += carbon_this_scan
        stats["total_carbon_traditional"] += CARBON_TRADITIONAL
        if model_used == "MobileNetV2":
            stats["mobilenet_count"] += 1
        else:
            stats["resnet_count"] += 1

        # -------- Classification --------
        with torch.no_grad():
            outputs = classifier(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted_class = torch.max(probabilities, 1)

        prediction_label = CLASS_NAMES[predicted_class.item()]
        confidence_value = round(confidence.item() * 100, 2)

        # -------- Grad-CAM --------
        gradcam_base64 = generate_gradcam(
            classifier,
            image_tensor,
            predicted_class.item(),
            model_used
        )

        # -------- Summary Logic --------
        if prediction_label == "notumor":
            severity    = "Low"
            summary     = "No tumor detected. MRI appears normal based on AI analysis."
            explanation = "The AI found no significant tumor-like regions in this MRI scan."
        else:
            severity = "High"
            summary  = (
                f"{prediction_label.capitalize()} tumor detected "
                f"with {confidence_value}% confidence. "
                "Please consult a neurologist."
            )
            explanation = (
                f"A {prediction_label} tumor-like region has been detected. "
                "The highlighted area in the heatmap shows where the AI focused. "
                "Please seek immediate medical attention."
            )

        carbon_saved     = round(CARBON_TRADITIONAL - carbon_this_scan, 4)
        carbon_saved_pct = round((carbon_saved / CARBON_TRADITIONAL) * 100, 1)

        return jsonify({
            "prediction":      prediction_label,
            "confidence":      confidence_value,
            "complexity_score": round(complexity_score, 3),
            "model_used":      model_used,
            "severity":        severity,
            "summary":         summary,
            "explanation":     explanation,
            "gradcam_image":   gradcam_base64,
            "carbon_emission": f"{carbon_this_scan} gCO₂e",
            "carbon_saved":    f"{carbon_saved_pct}%"
        })

    except Exception:
        traceback.print_exc()
        return jsonify({"error": "Prediction failed"}), 500


# -------------------------------
# RUN SERVER
# -------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)