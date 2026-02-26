import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
import glob
import os

# -------------------------------
# Complexity Pre-Screener CNN
# -------------------------------
class ComplexityCNN(nn.Module):
    def __init__(self):
        super(ComplexityCNN, self).__init__()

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
            nn.Linear(128, 1)  # logits (no sigmoid)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# -------------------------------
# Dataset
# -------------------------------
class MRIDataset(Dataset):
    def __init__(self, image_paths, labels):
        self.image_paths = image_paths
        self.labels = labels

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5],
                                 std=[0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        img = self.transform(img)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return img, label


# -------------------------------
# MAIN → TRAINING STARTS HERE
# -------------------------------
if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    image_paths = []
    labels = []

    # -------------------------------
    # SIMPLE CASES → label 0
    # -------------------------------
    for cls in ["notumor", "pituitary"]:
        paths = glob.glob(os.path.join("Training", cls, "*.*"))
        image_paths.extend(paths)
        labels.extend([0] * len(paths))

    # -------------------------------
    # COMPLEX CASES → label 1
    # -------------------------------
    for cls in ["glioma", "meningioma"]:
        paths = glob.glob(os.path.join("Training", cls, "*.*"))
        image_paths.extend(paths)
        labels.extend([1] * len(paths))

    print("Total images:", len(image_paths))
    print("Simple (0):", labels.count(0))
    print("Complex (1):", labels.count(1))

    if len(image_paths) == 0:
        raise ValueError("❌ No images found. Check Training folder structure.")

    dataset = MRIDataset(image_paths, labels)
    train_loader = DataLoader(dataset, batch_size=16, shuffle=True)

    # Model, loss, optimizer
    model = ComplexityCNN().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 5

    print("\n🚀 Training Complexity Pre-Screener CNN...\n")

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for images, lbls in train_loader:
            images = images.to(device)
            lbls = lbls.to(device).unsqueeze(1)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, lbls)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch [{epoch+1}/{epochs}] Loss: {total_loss / len(train_loader):.4f}")

    # Save model
    torch.save(model.state_dict(), "complexity_cnn.pth")
    print("\n✅ Training complete. Model saved as complexity_cnn.pth")