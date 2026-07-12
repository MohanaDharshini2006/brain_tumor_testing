import os
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from lime import lime_image
from skimage.segmentation import mark_boundaries
from torchcam.methods import GradCAM
from flask import Flask, render_template, request
from pathlib import Path
import re

# --------------------------------------------------
# Flask Setup
# --------------------------------------------------
app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

# Custom Jinja filter for regex search
@app.template_filter('regex_search')
def regex_search(text, pattern):
    """Search text with regex and return first match group"""
    try:
        match = re.search(pattern, text)
        return match.group(1) if match else None
    except Exception as e:
        print(f"Regex search error: {e}")
        return None

# --------------------------------------------------
# Model Setup
# --------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️  Using device: {DEVICE}")

# Load pretrained ResNet model
print("📦 Loading ResNet18 model...")
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = torch.nn.Linear(model.fc.in_features, 4)  # 4 tumor types (including no_tumor)

# Load trained weights
print("⏳ Loading pretrained weights from model.pth...")
try:
    model.load_state_dict(torch.load("model.pth", map_location=DEVICE), strict=False)
    print("✅ Model weights loaded successfully")
except FileNotFoundError:
    print("⚠️  model.pth not found - using ImageNet weights only")
except Exception as e:
    print(f"⚠️  Error loading model.pth: {e}")

model.to(DEVICE)
model.eval()
print("✅ Model ready")

# Define your class names
classes = ["glioma", "meningioma", "pituitary", "no_tumor"]

# Tumor type baseline characteristics (starting point, not deterministic)
TUMOR_CHARACTERISTICS = {
    "glioma": {
        "baseline_risk": 0.65,  # Starting point only
        "typical_severity": "high",
        "common_patterns": "fast-growing, high cellular activity"
    },
    "meningioma": {
        "baseline_risk": 0.25,  # Starting point only
        "typical_severity": "variable",
        "common_patterns": "slow-growing, variable presentation"
    },
    "pituitary": {
        "baseline_risk": 0.15,  # Starting point only
        "typical_severity": "variable",
        "common_patterns": "variable, often hormone-secreting"
    },
    "no_tumor": {
        "baseline_risk": 0.0,
        "typical_severity": "none",
        "common_patterns": "normal brain tissue"
    }
}

# Image transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# --------------------------------------------------
# Helper: Analyze Heatmap Severity
# --------------------------------------------------
def analyze_heatmap_severity(heatmap):
    """
    Analyze heatmap to estimate tumor severity based on:
    - Intensity: How strong are the model's activations?
    - Area: How much of the image is highlighted?
    
    Returns: severity_score (0-1), high_intensity_ratio, highlighted_area_ratio
    """
    # Calculate high-intensity regions (attention > threshold)
    intensity_threshold = 0.7
    high_intensity_mask = heatmap > intensity_threshold
    high_intensity_ratio = np.mean(high_intensity_mask)
    
    # Calculate significant activation regions (attention > 0.5)
    significant_threshold = 0.5
    significant_mask = heatmap > significant_threshold
    highlighted_area_ratio = np.mean(significant_mask)
    
    # Mean intensity of high-activation areas
    if high_intensity_ratio > 0:
        mean_high_intensity = np.mean(heatmap[high_intensity_mask])
    else:
        mean_high_intensity = 0
    
    # Severity: Combination of intensity and area
    # Strong, concentrated activation = higher severity
    intensity_component = mean_high_intensity * 0.6
    area_component = min(highlighted_area_ratio, 0.5) * 0.4  # Cap area contribution
    severity_score = (intensity_component + area_component) * 1.0
    severity_score = min(severity_score, 1.0)  # Cap at 1.0
    
    print(f"     📊 Heatmap Analysis:")
    print(f"        - High-intensity areas: {high_intensity_ratio*100:.1f}%")
    print(f"        - Highlighted area: {highlighted_area_ratio*100:.1f}%")
    print(f"        - Severity score: {severity_score:.2f}")
    
    return severity_score, high_intensity_ratio, highlighted_area_ratio

# --------------------------------------------------
# Helper: Calculate Dynamic Cancer Risk
# --------------------------------------------------
def calculate_dynamic_cancer_risk(pred_class, confidence, heatmap):
    """
    Calculate cancer risk dynamically based on:
    1. Model confidence (major factor)
    2. Heatmap severity (intensity + area)
    3. Tumor type (baseline only, not deterministic)
    
    Returns: cancer_risk_data dict with dynamic assessment
    """
    pred_class_lower = pred_class.lower()
    
    # Initialize result dict
    result = {
        "risk_level": "UNCERTAIN",
        "cancer_risk_percent": 0,
        "malignancy": "Unknown",
        "color": "secondary",
        "severity_indicator": "Unknown",
        "clinical_note": "",
        "recommendation": "",
        "confidence_note": ""
    }
    
    # Handle no_tumor specially
    if pred_class_lower == "no_tumor":
        result.update({
            "risk_level": "NONE",
            "cancer_risk_percent": 0,
            "malignancy": "None",
            "color": "info",
            "severity_indicator": "No abnormality",
            "clinical_note": "No tumor detected in the MRI scan. Brain tissue appears normal.",
            "recommendation": "Regular follow-up imaging if clinically indicated.",
            "confidence_note": f"Classification confidence: {confidence:.1f}%",
            "ai_limitation": "AI cannot determine exact malignancy without clinical diagnosis."
        })
        return result
    
    # Check confidence level first
    if confidence < 60:
        result.update({
            "risk_level": "UNCERTAIN - Low Confidence",
            "cancer_risk_percent": 50,
            "malignancy": "Requires Medical Evaluation",
            "color": "secondary",
            "severity_indicator": "Cannot Assess",
            "clinical_note": f"Model confidence is low ({confidence:.1f}%). AI cannot reliably assess severity. This requires qualified radiologist review.",
            "recommendation": "URGENT: Consult qualified radiologist for proper diagnosis. Do NOT rely on AI assessment.",
            "confidence_note": f"⚠️ Low confidence ({confidence:.1f}%)",
            "ai_limitation": "AI cannot determine exact malignancy without clinical diagnosis."
        })
        return result
    
    # Analyze heatmap severity
    severity_score, high_intensity_ratio, highlighted_area_ratio = analyze_heatmap_severity(heatmap)
    
    # Get tumor baseline (starting point only)
    if pred_class_lower not in TUMOR_CHARACTERISTICS:
        baseline_risk = 0.5
        typical_severity = "unknown"
    else:
        baseline_risk = TUMOR_CHARACTERISTICS[pred_class_lower]["baseline_risk"]
        typical_severity = TUMOR_CHARACTERISTICS[pred_class_lower]["typical_severity"]
    
    # Calculate confidence boost/penalty
    confidence_normalized = confidence / 100.0
    if confidence < 70:
        confidence_boost = 0.8  # Reduce reliability
        confidence_note_text = f"(Moderate confidence: {confidence:.1f}%)"
    elif confidence < 80:
        confidence_boost = 0.9
        confidence_note_text = f"(Good confidence: {confidence:.1f}%)"
    else:
        confidence_boost = 1.0
        confidence_note_text = f"(High confidence: {confidence:.1f}%)"
    
    # Dynamic risk calculation
    # Formula: baseline_risk * confidence_boost * (1 + severity_score)
    # Severity_score heavily influences final assessment
    dynamic_risk = baseline_risk * confidence_boost * (1.0 + severity_score * 1.5)
    dynamic_risk = min(max(dynamic_risk, 0), 1.0)  # Clamp to 0-1
    risk_percent = int(dynamic_risk * 100)
    
    # Determine risk category based on multiple factors
    if severity_score < 0.15 and highlighted_area_ratio < 0.1:
        # Very small tumor, minimal activation
        risk_level = "LOW"
        color = "success"
        malignancy_desc = "Low-Risk Features"
    elif severity_score < 0.35:
        risk_level = "MODERATE"
        color = "warning"
        malignancy_desc = "Moderate Severity"
    elif severity_score < 0.60:
        risk_level = "HIGH"
        color = "danger"
        malignancy_desc = "High-Risk Features"
    else:
        # High severity
        risk_level = "CRITICAL"
        color = "dark"
        malignancy_desc = "Critical Severity"
    
    # Adjust for tumor type baseline if severity is unclear
    if severity_score < 0.25 and baseline_risk < 0.3:
        risk_level = "LOW"
        color = "success"
        risk_percent = max(5, risk_percent)  # At least 5% due to classification
    
    # Build clinical note
    if severity_score > 0.6:
        severity_desc = "extensive and intense"
        concern = "HIGH"
    elif severity_score > 0.4:
        severity_desc = "significant"
        concern = "MODERATE"
    else:
        severity_desc = "localized"
        concern = "MODERATE"
    
    region_desc = (
        "multiple regions with high-intensity activation" if high_intensity_ratio > 0.2 else
        "concentrated in a localized region"
    )
    
    result.update({
        "risk_level": risk_level,
        "cancer_risk_percent": risk_percent,
        "malignancy": malignancy_desc,
        "color": color,
        "severity_indicator": f"{severity_desc.upper()} - Severity Score: {severity_score:.2f}",
        "clinical_note": (
            f"Detected lesion classified as {pred_class} with {concern} concern level. "
            f"Activation pattern is {severity_desc} and {region_desc}. "
            f"Model confidence: {confidence:.1f}%. "
            f"This assessment is based on AI pattern recognition only."
        ),
        "recommendation": (
            f"⚠️ PROFESSIONAL MEDICAL EVALUATION REQUIRED. "
            f"AI assessment shows {risk_level} risk features. "
            f"Consult qualified radiologist and oncologist for proper diagnosis and grading. "
            f"AI cannot determine exact malignancy grade without clinical examination and biopsy if indicated."
        ),
        "confidence_note": confidence_note_text,
        "ai_limitation": "AI cannot determine exact malignancy without clinical diagnosis."
    })
    
    return result

# --------------------------------------------------
# Helper: Predict function for LIME (no gradients)
# --------------------------------------------------
def batch_predict_for_lime(images, model):
    """Simple batch prediction for LIME - no gradients, no hooks"""
    model.eval()
    with torch.no_grad():
        try:
            batch = torch.stack([transform(Image.fromarray(img)) for img in images], dim=0).to(DEVICE)
            logits = model(batch)
            probs = F.softmax(logits, dim=1).cpu().numpy()
        except Exception as e:
            print(f"Error in batch_predict_for_lime: {e}")
            return np.zeros((len(images), 4))
    return probs

# --------------------------------------------------
# Explain and visualize (Fixed Version)
# --------------------------------------------------
def explain_and_plot(model, img_tensor, class_names, lime_samples=50):
    """Generate explanations - simplified to avoid hook conflicts"""
    model.eval()
    
    print("  1️⃣  Getting initial prediction...")
    # Get initial prediction (no gradients)
    with torch.no_grad():
        input_tensor = img_tensor.unsqueeze(0).to(DEVICE)
        output = model(input_tensor)
    pred_class = int(output.argmax(dim=1).cpu().numpy()[0])
    confidence = F.softmax(output, dim=1)[0, pred_class].item() * 100
    print(f"     Prediction: {class_names[pred_class]} ({confidence:.1f}% confidence)")
    
    # --------------- Simple Gradient-based Visualization ----------------
    print("  2️⃣  Generating attention visualization...")
    try:
        # Create a simple gradient-based visualization
        input_for_grad = img_tensor.unsqueeze(0).to(DEVICE)
        input_for_grad.requires_grad = True
        
        # Forward pass
        output_grad = model(input_for_grad)
        
        # Get the target class output
        target_class_output = output_grad[0, pred_class]
        
        # Backward pass to get gradients
        target_class_output.backward()
        
        # Get gradients
        gradients = input_for_grad.grad.abs().mean(dim=1)[0].cpu().detach().numpy()
        
        # Normalize gradients to 0-1 range
        heatmap = (gradients - gradients.min()) / (gradients.max() - gradients.min() + 1e-8)
        
        # Resize to match input image size (224x224)
        from scipy import ndimage
        heatmap = ndimage.zoom(heatmap, 224/heatmap.shape[0], order=1)
        
        print(f"     ✅ Attention map created")
    except Exception as e:
        print(f"     ⚠️  Gradient error: {e}")
        # Fallback: create a simple attention map
        heatmap = np.ones((224, 224)) * 0.5
    
    # --------------- Generate Visualization ----------------
    print("  3️⃣  Creating visualization images...")
    try:
        pil_img = transforms.ToPILImage()(img_tensor).convert("RGB")
        
        # Create figure with 2 subplots
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=100)
        
        # Original MRI
        axes[0].imshow(pil_img)
        axes[0].set_title("Original MRI Scan", fontsize=12, fontweight='bold')
        axes[0].axis("off")
        
        # Attention heatmap overlay
        axes[1].imshow(pil_img)
        axes[1].imshow(heatmap, cmap="jet", alpha=0.5)
        axes[1].set_title(f"AI Attention Map\n{class_names[pred_class]}", fontsize=12, fontweight='bold')
        axes[1].axis("off")
        
        plt.tight_layout()
        explanation_path = UPLOAD_FOLDER / "explanation.png"
        fig.savefig(explanation_path, dpi=100, bbox_inches='tight', pad_inches=0.1)
        plt.close(fig)
        print(f"     ✅ Visualization saved")
    except Exception as e:
        print(f"     ❌ Visualization error: {e}")
        explanation_path = UPLOAD_FOLDER / "explanation.png"
    
    # --------------- Generate Text Explanation ----------------
    print("  4️⃣  Generating clinical explanation text...")
    
    # Get dynamic cancer risk assessment (now uses heatmap + confidence)
    pred_class_name = class_names[pred_class]
    cancer_risk = calculate_dynamic_cancer_risk(pred_class_name, confidence, heatmap)
    
    # Enhanced text explanation with dynamic cancer risk
    text_explanation = (
        f"<strong>🔬 Tumor Classification:</strong> {pred_class_name.upper()}<br>"
        f"<strong>📊 Model Confidence:</strong> {confidence:.1f}%<br>"
        f"<strong>🚨 Risk Assessment:</strong> {cancer_risk['risk_level']}<br>"
        f"<strong>📈 Risk Score:</strong> {cancer_risk['cancer_risk_percent']}%<br>"
        f"<strong>📋 Severity:</strong> {cancer_risk['severity_indicator']}<br><br>"
        f"<strong>📝 Clinical Analysis:</strong><br>"
        f"{cancer_risk['clinical_note']}<br><br>"
        f"<strong>💊 Recommendation:</strong><br>"
        f"{cancer_risk['recommendation']}<br><br>"
        f"<strong>⚠️ AI Limitation:</strong><br>"
        f"{cancer_risk['ai_limitation']}"
    )
    
    print(f"     ✅ Text explanation generated")
    print(f"     📊 Risk Assessment: {cancer_risk['risk_level']} ({cancer_risk['cancer_risk_percent']}%)")
    
    print(f"  ✅ All processing complete")
    return explanation_path, pred_class_name, text_explanation, cancer_risk

# --------------------------------------------------
# Flask Routes
# --------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        try:
            print("\n" + "="*60)
            print("📊 PROCESSING IMAGE UPLOAD")
            print("="*60)
            
            file = request.files.get("file")
            
            # Validate file
            if not file or file.filename == '':
                print("❌ No file selected")
                return render_template("index.html", error="No file selected"), 400
            
            print(f"📁 Uploaded filename: {file.filename}")
            print(f"📊 File size: {len(file.read())} bytes")
            file.seek(0)  # Reset file pointer
            
            # Save uploaded file
            img_path = UPLOAD_FOLDER / file.filename
            file.save(img_path)
            print(f"✅ File saved to: {img_path}")
            
            # Verify file exists
            if not img_path.exists():
                print(f"❌ File not saved properly")
                return render_template("index.html", error="Failed to save file"), 500
            
            # Load and process image
            print("🖼️  Loading image...")
            img = Image.open(img_path).convert("RGB")
            img_size = img.size
            print(f"✅ Image loaded. Size: {img_size}")
            
            img_t = transform(img)
            print(f"✅ Image transformed to tensor")
            
            # Generate explanation
            print("🧠 Generating predictions and explanations...")
            explanation_path, pred_class, text_explanation, cancer_risk = explain_and_plot(model, img_t, classes)
            print(f"✅ Prediction: {pred_class}")
            print(f"✅ Cancer Risk: {cancer_risk['risk_level']} ({int(cancer_risk['cancer_risk_percent'])}%)")
            print(f"✅ Explanation text length: {len(text_explanation)} chars")
            
            # Verify explanation image exists
            if explanation_path.exists():
                print(f"✅ Explanation image saved: {explanation_path}")
                print(f"   Size: {explanation_path.stat().st_size} bytes")
            else:
                print(f"⚠️  Explanation image not found at {explanation_path}")
            
            # Construct relative path for template
            rel_path = explanation_path.name  # Just the filename
            print(f"📍 Relative path for template: uploads/{rel_path}")
            
            print("="*60)
            print("✅ ALL PROCESSING COMPLETE - RETURNING RESULTS PAGE")
            print("="*60 + "\n")
            
            return render_template(
                "index.html",
                pred_class=pred_class,
                explanation_path=rel_path,
                text_explanation=text_explanation,
                cancer_risk=cancer_risk
            )
        
        except Exception as e:
            print(f"\n❌ ERROR in index route:")
            print(f"   {str(e)}\n")
            import traceback
            traceback.print_exc()
            print("="*60 + "\n")
            return render_template("index.html", error=f"Error: {str(e)}"), 500
    
    return render_template("index.html")

# --------------------------------------------------
# Run the App
# --------------------------------------------------
if __name__ == "__main__":
    print("\n" + "="*60)
    print("🧠 BrainAI - Medical Brain Tumor Detection")
    print("="*60)
    print(f"📍 Server: http://127.0.0.1:5000")
    print(f"📁 Uploads: {UPLOAD_FOLDER}")
    print(f"📊 Model classes: {classes}")
    print(f"🖥️  Device: {DEVICE}")
    print("="*60 + "\n")
    
    app.run(debug=True, host="127.0.0.1", port=5000, use_reloader=False)
