"""
Disease Detection Agent (Agent 2)
Precision Agriculture Multi-Agent System
Inference & Serving Agent: Uses the ResNet9 model trained in disease_cnn.ipynb
Does NOT re-train: loads saved weights and provides real-time diagnosis.
"""

import os
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torchvision.transforms as transforms
    HAS_TORCHVISION = True
except ImportError:
    HAS_TORCHVISION = False

from .config import (
    PROJECT_ROOT,
    MODEL_DIR,
    OUTPUTS_DIR,
    REPORTS_DIR,
    PREDICTIONS_DIR,
    MODEL_WEIGHTS_PATH,
    MODEL_COMPLETE_PATH,
    LABEL_MAP_PATH,
    IMG_SIZE,
)


# ============================================================
# 1. RESNET9 MODEL ARCHITECTURE (MATCHES NOTEBOOK)
# ============================================================

def ConvBlock(in_channels, out_channels, pool=False):
    layers = [
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    ]
    if pool:
        layers.append(nn.MaxPool2d(4))
    return nn.Sequential(*layers)


class ResNet9(nn.Module):
    """
    ResNet9 architecture matching the model trained in disease_cnn.ipynb.
    """
    def __init__(self, in_channels: int = 3, num_classes: int = 23):
        super().__init__()
        self.conv1 = ConvBlock(in_channels, 64)
        self.conv2 = ConvBlock(64, 128, pool=True)
        self.res1 = nn.Sequential(ConvBlock(128, 128), ConvBlock(128, 128))

        self.conv3 = ConvBlock(128, 256, pool=True)
        self.conv4 = ConvBlock(256, 512, pool=True)
        self.res2 = nn.Sequential(ConvBlock(512, 512), ConvBlock(512, 512))

        self.classifier = nn.Sequential(
            nn.MaxPool2d(4),
            nn.Flatten(),
            nn.Linear(512, num_classes),
        )

    def forward(self, xb):
        out = self.conv1(xb)
        out = self.conv2(out)
        out = self.res1(out) + out
        out = self.conv3(out)
        out = self.conv4(out)
        out = self.res2(out) + out
        out = self.classifier(out)
        return out


# ============================================================
# 2. IMAGE PREPROCESSING FOR INFERENCE
# ============================================================

def preprocess_image(image_input, img_size: int = IMG_SIZE):
    """
    Preprocess image tensor for ResNet9 inference.
    Accepts a filepath (str/Path) or a PIL Image.
    """
    if isinstance(image_input, (str, Path)):
        img = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, Image.Image):
        img = image_input.convert("RGB")
    else:
        raise ValueError(f"Unsupported image input type: {type(image_input)}")

    if HAS_TORCHVISION:
        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])
        tensor = transform(img)
    else:
        img_resized = img.resize((img_size, img_size), Image.BILINEAR)
        arr = np.array(img_resized, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1)

    return tensor.unsqueeze(0)  # Shape: (1, 3, 256, 256)


# ============================================================
# 3. DISEASE DETECTION AGENT (SERVING & INFERENCE)
# ============================================================

class DiseaseAgent:
    """
    Agent 2: Disease Detection Agent.
    Loads pre-trained ResNet9 weights from disease_cnn.ipynb.
    Does not retrain — provides instant diagnosis and orchestrator integration.
    """
    def __init__(self, weights_path: Path = MODEL_WEIGHTS_PATH, label_map_path: Path = LABEL_MAP_PATH, device=None):
        self.weights_path = Path(weights_path)
        self.label_map_path = Path(label_map_path)

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # 1. Load class labels
        self.classes = []
        self.idx_to_label = {}
        self.label_to_idx = {}
        self._load_label_map()

        # 2. Initialize and load model
        self.num_classes = len(self.classes) if self.classes else 23
        self.model = ResNet9(in_channels=3, num_classes=self.num_classes).to(self.device)
        self._load_trained_weights()
        self.model.eval()

    def _load_label_map(self):
        target_map = self.label_map_path
        if hasattr(self, "num_classes") and self.num_classes == 23 and (MODEL_DIR / "label_map_23.json").exists():
            target_map = MODEL_DIR / "label_map_23.json"
        elif hasattr(self, "num_classes") and self.num_classes == 38 and (MODEL_DIR / "label_map_38.json").exists():
            target_map = MODEL_DIR / "label_map_38.json"

        if target_map.exists():
            try:
                with open(target_map, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.classes = data.get("classes", [])
                    self.idx_to_label = {int(k): v for k, v in data.get("idx_to_label", {}).items()}
                    self.label_to_idx = data.get("label_to_idx", {})
            except Exception as e:
                print(f"[DiseaseAgent] Warning loading label map: {e}")

    def _load_trained_weights(self):
        # Look for weights in order of priority:
        candidate_paths = [
            self.weights_path,
            MODEL_COMPLETE_PATH,
            MODEL_DIR / "trained_model.pth",
            MODEL_DIR / "trained_model_complete.pth",
        ]
        loaded = False
        for p in candidate_paths:
            if p.exists() and p.stat().st_size > 1024:  # Non-empty weight file
                try:
                    if str(p).endswith("_complete.pth"):
                        loaded_model = torch.load(p, map_location=self.device, weights_only=False)
                        if isinstance(loaded_model, nn.Module):
                            self.model = loaded_model.to(self.device)
                        else:
                            self.model.load_state_dict(loaded_model)
                    else:
                        state_dict = torch.load(p, map_location=self.device, weights_only=True)
                        if "classifier.2.weight" in state_dict:
                            ckpt_classes = state_dict["classifier.2.weight"].shape[0]
                            self.num_classes = ckpt_classes
                            self.model = ResNet9(in_channels=3, num_classes=ckpt_classes).to(self.device)
                            self._load_label_map()
                        self.model.load_state_dict(state_dict)
                    print(f"[DiseaseAgent] Loaded trained weights from: {p.name} ({self.num_classes} classes)")
                    loaded = True
                    break
                except Exception as e:
                    print(f"[DiseaseAgent] Error loading {p}: {e}")

        if not loaded:
            print("[DiseaseAgent] Note: Pre-trained weights file is currently empty or pending download.")
            print("  If trained on Google Colab, copy 'trained_model.pth' to agents/disease_agent/model/.")

    def predict(self, image_input, save: bool = True):
        """
        Runs inference on an image and returns diagnosis details.
        Automatically logs predictions to outputs/predictions/ folder.
        """
        tensor = preprocess_image(image_input, IMG_SIZE).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1)
            top_prob, top_idx = torch.topk(probs, k=min(3, self.num_classes))

        idx = top_idx[0][0].item()
        confidence = float(top_prob[0][0].item()) * 100
        class_name = self.idx_to_label.get(idx, f"Class_{idx}")

        # Parse plant species and condition
        if "___" in class_name:
            plant, condition = class_name.split("___", 1)
        elif "_" in class_name:
            parts = class_name.split("_", 1)
            plant, condition = parts[0], parts[1]
        else:
            plant, condition = class_name, "Unknown"

        is_healthy = "healthy" in condition.lower() or "healthy" in plant.lower()
        status = "Healthy" if is_healthy else "Diseased"

        top3 = []
        for i in range(len(top_idx[0])):
            c_idx = top_idx[0][i].item()
            c_name = self.idx_to_label.get(c_idx, f"Class_{c_idx}")
            c_prob = float(top_prob[0][i].item()) * 100
            top3.append({"class": c_name, "confidence_pct": round(c_prob, 2)})

        img_name = Path(image_input).name if isinstance(image_input, (str, Path)) else "in_memory_image"
        result = {
            "status": "success",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "image": img_name,
            "class_name": class_name,
            "plant": plant.replace("_", " "),
            "condition": condition.replace("_", " "),
            "health_status": status,
            "confidence_pct": round(confidence, 2),
            "is_healthy": is_healthy,
            "top_predictions": top3,
        }

        if save:
            self._save_prediction(result)

        return result

    def _save_prediction(self, result: dict):
        """
        Saves individual prediction JSON and appends to predictions history log CSV.
        """
        PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        # 1. Save latest prediction JSON
        latest_file = PREDICTIONS_DIR / "latest_prediction.json"
        with open(latest_file, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

        # 2. Append to predictions history log CSV
        log_file = PREDICTIONS_DIR / "predictions_log.csv"
        log_entry = pd.DataFrame([{
            "timestamp": result.get("timestamp"),
            "image": result.get("image"),
            "plant": result.get("plant"),
            "condition": result.get("condition"),
            "health_status": result.get("health_status"),
            "confidence_pct": result.get("confidence_pct"),
            "is_healthy": result.get("is_healthy"),
        }])
        if log_file.exists():
            log_entry.to_csv(log_file, mode="a", header=False, index=False)
        else:
            log_entry.to_csv(log_file, mode="w", header=True, index=False)

    def process(self, request_payload: dict):
        """
        Standard agent interface called by the Orchestrator.
        Expects payload with 'image_path'.
        """
        image_path = request_payload.get("image_path")
        if not image_path:
            return {"status": "error", "message": "Missing 'image_path' in request"}

        return self.predict(image_path)


# ============================================================
# 4. STANDALONE TESTING / DEMO RUN
# ============================================================

def main():
    import sys
    print("=" * 60)
    print(" DISEASE DETECTION AGENT (AGENT 2) — INFERENCE MODE")
    print("=" * 60)

    agent = DiseaseAgent()

    # If an image argument is provided
    if len(sys.argv) > 1 and not sys.argv[1].startswith("--"):
        img_path = sys.argv[1]
        print(f"\nAnalyzing image: {img_path}")
        result = agent.predict(img_path)
    else:
        # Default demo: test on a sample image from Agent 1 test split
        test_csv = PROJECT_ROOT / "agents" / "data_preprocessing_agent" / "outputs" / "cleaned_datasets" / "PlantVillage" / "test.csv"
        if test_csv.exists():
            df = pd.read_csv(test_csv, nrows=1)
            img_path = df["image_path"].iloc[0]
            actual = df["label"].iloc[0]
            print(f"\nRunning demo inference on sample test image:")
            print(f"Image  : {Path(img_path).name}")
            print(f"Actual : {actual}")
            result = agent.predict(img_path)
        else:
            print("No test image found. Usage: python -m agents.disease_agent.agent <path_to_leaf.jpg>")
            return

    print("\n========== DIAGNOSIS RESULT ==========")
    print(f"Plant         : {result['plant']}")
    print(f"Condition     : {result['condition']}")
    print(f"Health Status : {result['health_status']}")
    print(f"Confidence    : {result['confidence_pct']}%")
    print("\nTop Candidates:")
    for c in result.get("top_predictions", []):
        print(f" - {c['class']}: {c['confidence_pct']}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
