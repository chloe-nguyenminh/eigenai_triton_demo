from tritonclient.http import InferenceServerClient
import contextlib
import time
import os
import glob
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches


# Wait for the Triton server to start
triton_client = InferenceServerClient(url="localhost:8000", verbose=False, ssl=False)

# Wait until model is ready
for _ in range(10):
    with contextlib.suppress(Exception):
        assert triton_client.is_model_ready('yolo')
        break
    time.sleep(1)

print("Triton server is ready and model is loaded.")

from ultralytics import YOLO
import json

with open('yolo_classes.json', 'r') as f:
    class_json = json.load(f)
class_map = class_json['class']  # keys are strings

# Load the Triton Server model
model = YOLO("http://localhost:8000/yolo", task="detect")


input_folder = "input"
output_folder = "output"
os.makedirs(output_folder, exist_ok=True)

# Get all image files in input folder (supports jpg, png, jpeg)
img_files = glob.glob(os.path.join(input_folder, '*.[jp][pn]g'))

for image_path in img_files:
    # Run YOLO inference
    results = model(image_path)
    
    # Read image and convert for matplotlib
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    fig, ax = plt.subplots(1)
    ax.imshow(img_rgb)
    
    # Draw predictions
    for result in results:
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            for xyxy, cls, conf in zip(boxes.xyxy, boxes.cls, boxes.conf):
                class_id = int(cls.item())
                class_name = class_map[str(class_id)]
                x1, y1, x2, y2 = map(int, xyxy.tolist())
                width, height = x2 - x1, y2 - y1
                
                rect = patches.Rectangle(
                    (x1, y1), width, height, linewidth=2,
                    edgecolor='lime', facecolor='none'
                )
                ax.add_patch(rect)
                # Small font
                ax.text(
                    x1, y1 - 5,
                    f"{class_name} {conf.item():.2f}",
                    color='black',
                    fontsize=8,
                    bbox=dict(facecolor='lime', alpha=0.5, edgecolor='none')
                )
    
    ax.axis('off')
    plt.tight_layout(pad=0)
    
    # Save with the same base filename to output folder
    base_name = os.path.basename(image_path)
    output_path = os.path.join(output_folder, base_name)
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    print(f"Saved: {output_path}")

