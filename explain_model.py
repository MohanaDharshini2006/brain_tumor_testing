import torch
import torch.nn as nn
from torchvision import models, transforms
from torchcam.methods import GradCAM
from PIL import Image
import matplotlib.pyplot as plt
import os

# Classes
CLASSES = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]

# Paths
MODEL_PATH = "model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
print("🧠 Loading model...")
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()

print("✅ Model loaded successfully!")

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Ask for test image
image_path = input("Enter the path to a test MRI image: ").strip()
if not os.path.exists(image_path):
    print("❌ Error: Image file not found.")
    exit()

# Load image
image = Image.open(image_path).convert("RGB")
input_tensor = transform(image).unsqueeze(0).to(DEVICE)

# Use Grad-CAM (important: requires gradients)
cam_extractor = GradCAM(model, target_layer='layer4')

# Enable gradient tracking
input_tensor.requires_grad = True
outputs = model(input_tensor)
probabilities = torch.softmax(outputs, dim=1)
confidence, pred_idx = torch.max(probabilities, dim=1)
label = CLASSES[pred_idx.item()]

# Generate CAM
activation_map = cam_extractor(pred_idx.item(), outputs)[0].squeeze(0).cpu()

# Plot explanation
plt.figure(figsize=(6,6))
plt.imshow(image)
plt.imshow(activation_map, cmap='jet', alpha=0.5)
plt.axis('off')

save_path = "explanation.png"
plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
plt.show()

print(f"🩺 Prediction: {label} ({confidence.item()*100:.2f}% confidence)")
print(f"📊 Explanation heatmap saved at: {os.path.abspath(save_path)}")
print(f"💬 Model focused on highlighted red areas to classify this as {label}.")

ru