import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os

# -------------------------------
# CONFIG
# -------------------------------
TEST_DIR = "Testing"   # folder with class subfolders
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
THRESHOLD = 0.5

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']

# -------------------------------
# IMAGE TRANSFORM
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5],
                         std=[0.5, 0.5, 0.5])
])

# -------------------------------
# COMPLEXITY CNN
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
# LOAD MODELS
# -------------------------------
def load_complexity_model():
    model = ComplexityCNN().to(DEVICE)
    model.load_state_dict(torch.load("complexity_cnn.pth", map_location=DEVICE))
    model.eval()
    return model


def load_mobilenet():
    model = models.mobilenet_v2(pretrained=False)
    model.classifier[1] = nn.Linear(model.last_channel, 4)
    model.load_state_dict(torch.load("mobilenetv2.pth", map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


def load_resnet():
    model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, 4)
    model.load_state_dict(torch.load("resnet18.pth", map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


# -------------------------------
# RUN CHECK
# -------------------------------
def check_models():
    complexity_model = load_complexity_model()
    mobilenet = load_mobilenet()
    resnet = load_resnet()

    print("\n🔍 Running inference check...\n")

    for class_name in os.listdir(TEST_DIR):
        class_path = os.path.join(TEST_DIR, class_name)

        if not os.path.isdir(class_path):
            continue

        images = os.listdir(class_path)[:2]  # check 2 images per class

        for img_name in images:
            img_path = os.path.join(class_path, img_name)

            image = Image.open(img_path).convert("RGB")
            image = transform(image).unsqueeze(0).to(DEVICE)

            # Complexity score
            with torch.no_grad():
                score = torch.sigmoid(complexity_model(image)).item()

            # Routing
            if score <= THRESHOLD:
                classifier = mobilenet
                model_used = "MobileNetV2"
            else:
                classifier = resnet
                model_used = "ResNet18"

            # Classification
            with torch.no_grad():
                outputs = classifier(image)
                probs = torch.softmax(outputs, dim=1)
                conf, pred = torch.max(probs, 1)

            print(f"🖼️ Image: {img_name}")
            print(f"   True class     : {class_name}")
            print(f"   Complexity     : {score:.3f}")
            print(f"   Model used     : {model_used}")
            print(f"   Prediction     : {CLASS_NAMES[pred.item()]}")
            print(f"   Confidence     : {conf.item()*100:.2f}%")
            print("-" * 40)


# -------------------------------
# RUN
# -------------------------------
if __name__ == "__main__":
    check_models()