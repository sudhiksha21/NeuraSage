import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# -------------------------------
# CONFIG
# -------------------------------
DATA_DIR = "Training"   # uses your existing folder
BATCH_SIZE = 32
EPOCHS = 10
LR = 1e-4
NUM_CLASSES = 4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------
# TRANSFORMS
# -------------------------------
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5],
                         std=[0.5, 0.5, 0.5])
])

# -------------------------------
# DATASET & LOADER
# -------------------------------
train_dataset = datasets.ImageFolder(
    root=DATA_DIR,
    transform=train_transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

print("Classes:", train_dataset.classes)
print("Total training images:", len(train_dataset))

# -------------------------------
# MODEL: ResNet18
# -------------------------------
model = models.resnet18(pretrained=True)

# Replace final FC layer for 4 classes
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

model = model.to(device)

# -------------------------------
# LOSS & OPTIMIZER
# -------------------------------
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# -------------------------------
# TRAINING LOOP
# -------------------------------
print("\n🚀 Training ResNet18...\n")

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    acc = 100 * correct / total
    print(f"Epoch [{epoch+1}/{EPOCHS}] "
          f"Loss: {running_loss/len(train_loader):.4f} "
          f"Accuracy: {acc:.2f}%")

# -------------------------------
# SAVE MODEL
# -------------------------------
torch.save(model.state_dict(), "resnet18.pth")
print("\n✅ ResNet18 training complete. Model saved as resnet18.pth")