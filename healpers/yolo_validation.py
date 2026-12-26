from pathlib import Path

from ultralytics import YOLO

project_root = Path(__file__).resolve().parents[1]

# Load your custom-trained best weights
model = YOLO(project_root / "runs/detect/runs/archmind/yolo_archmind/weights/best.pt")

# Predict on a single image, folder, or video
results = model.predict(
    source=project_root / "outputs/design_4.png",
    conf=0.25,       # Confidence threshold
    imgsz=640,       # Match your training imgsz
    save=True        # Saves annotated output to runs/detect/predict
)

# Inspect detected boxes, classes, and confidence scores
for r in results:
    for box in r.boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        confidence = float(box.conf[0])
        coords = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
        print(f"{label}: {confidence:.2f} at {coords}")
