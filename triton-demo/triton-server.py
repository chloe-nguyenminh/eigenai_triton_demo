import os
import glob
import time
import json
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
import contextlib

from tritonclient.http import InferenceServerClient
from ultralytics import YOLO
import numpy as np

def to_serializable(obj):
    """Convert objects for JSON serialization."""
    if hasattr(obj, 'tolist'):
        return obj.tolist()
    elif isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    elif isinstance(obj, (float, int, str, type(None), bool)):
        return obj
    elif isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [to_serializable(x) for x in obj]
    elif hasattr(obj, '__dict__'):  # For Boxes, Masks, etc.
        # Some Ultralytics objects (like Boxes) have their own .xyxy/.cls/.conf fields
        base = obj.__dict__.copy()
        # Unwrap known tensor fields inside Boxes
        for key in list(base.keys()):
            base[key] = to_serializable(base[key])
        return base
    else:
        return str(obj)  # Fallback for anything unknown


# ========== 1. Wait for Triton Inference Server and YOLO model ==========
triton_client = InferenceServerClient(url="localhost:8000", verbose=False, ssl=False)
for _ in range(10):
    with contextlib.suppress(Exception):
        if triton_client.is_model_ready('yolo'):
            break
    time.sleep(1)
else:
    raise RuntimeError("Triton server or model 'yolo' not ready after 10 seconds.")

print("Triton server is ready and model is loaded.")

# ========== 2. Load class names ==========
with open('yolo_classes.json', 'r') as f:
    class_map = json.load(f)['class']  # keys are strings

# ========== 3. Load YOLO model from Triton ==========
model = YOLO("http://localhost:8000/yolo", task="detect")

# ========== 4. Setup input/output folders ==========
input_folder = "input"
output_folder = "output"
os.makedirs(output_folder, exist_ok=True)

# ========== 5. Find images ==========
img_files = glob.glob(os.path.join(input_folder, '*.[jp][pn]g'))  # jpg/jpeg/png

# ========== 6. Run inference and plot predictions ==========
for image_path in img_files:
    # Inference
    results = model(image_path)
    backend_outputs = []
    for idx, result in enumerate(results):
        # Only keep a whitelist of useful keys, or remove large ones
        result_dict = result.__dict__.copy()
        # Remove large/unwanted keys
        for k in ['orig_img', 'im', 'path']:
            result_dict.pop(k, None)
        backend_outputs.append(to_serializable(result_dict))
    out_json_path = os.path.join(
        output_folder,
        os.path.splitext(os.path.basename(image_path))[0] + "_backend.json"
    )
    with open(out_json_path, 'w') as f:
        json.dump(backend_outputs, f, indent=2)
    print(f"Saved backend output: {out_json_path}")


    # Save to JSON
    out_json_path = os.path.join(output_folder, os.path.splitext(os.path.basename(image_path))[0] + "_backend.json")
    with open(out_json_path, 'w') as f:
        json.dump(backend_outputs, f, indent=2)
    print(f"Saved backend output: {out_json_path}")

    # Load image for plotting
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(1)
    ax.imshow(img_rgb)

    # Draw bounding boxes and class labels
    for result in results:
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            for xyxy, cls, conf in zip(boxes.xyxy, boxes.cls, boxes.conf):
                class_id = int(cls.item())
                class_name = class_map[str(class_id)]
                x1, y1, x2, y2 = map(int, xyxy.tolist())
                width, height = x2 - x1, y2 - y1

                rect = patches.Rectangle((x1, y1), width, height,
                                        linewidth=2, edgecolor='lime', facecolor='none')
                ax.add_patch(rect)
                ax.text(x1, y1 - 5, f"{class_name} {conf.item():.2f}",
                        color='black', fontsize=8,
                        bbox=dict(facecolor='lime', alpha=0.5, edgecolor='none'))

    ax.axis('off')
    plt.tight_layout(pad=0)

    # Save output image
    output_path = os.path.join(output_folder, os.path.basename(image_path))
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    print(f"Saved: {output_path}")
