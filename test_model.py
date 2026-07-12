import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os

# -----------------------------------------------
# Setup
# -----------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "model.pth"

# ✅ Match your dataset folders exactly
CLASSES = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]

# -----------------------------------------------
# Load Model
# -----------------------------------------------
print("🧠 Loading model...")

model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))

state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(state_dict, strict=False)
model.to(DEVICE)
model.eval()

print("✅ Model loaded successfully!")

# -----------------------------------------------
# Image Transform
# -----------------------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# -----------------------------------------------
# Prediction
# -----------------------------------------------
image_path = input("Enter the path to a test MRI image: ").strip()

if not os.path.exists(image_path):
    print("❌ Error: Image file not found.")
    exit()

image = Image.open(image_path).convert("RGB")
image_tensor = transform(image).unsqueeze(0).to(DEVICE)

with torch.no_grad():
    outputs = model(image_tensor)
    _, predicted = torch.max(outputs, 1)
    label = CLASSES[predicted.item()]

print(f"🩺 Prediction: {label}")
