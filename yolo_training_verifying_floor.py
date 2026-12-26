from ultralytics import YOLO

def main():
    model = YOLO("yolo26n.pt")

    model.train(
        data="yolo/data.yaml",
        epochs=100,
        imgsz=640,
        batch=8,
        device=0,
        workers=4,
        project="runs/archmind",
        name="yolo_archmind",
    )

if __name__ == "__main__":
    main()
