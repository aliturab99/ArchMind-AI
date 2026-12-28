# from ultralytics import YOLO
# from multiprocessing import freeze_support


# def main():
#     model = YOLO("yolo26s-seg.pt")

#     model.train(
#         data="./floor-plan-dataset/data.yaml",
#         epochs=100,
#         imgsz=640,
#         batch=8,
#         workers=4,
#         device=0,

#     )


# if __name__ == "__main__":
#     # freeze_support()
#     main()

# from ultralytics import YOLO

# model = YOLO("yolo26s-seg.pt")

# print("Task:", model.task)
# print("Model:", model.model.yaml.get("yaml_file"))


from pathlib import Path
from ultralytics import YOLO
import traceback

def main():
    print("Starting ArchMind YOLO training...", flush=True)

    print("Checking dataset...", flush=True)

    yaml_path = Path("data-seg.yaml")

    if not yaml_path.exists():
        yaml_path = Path("floor-plan-segmentation-clean/data-seg.yaml")

    print("Current directory:", Path.cwd(), flush=True)
    print("YAML path:", yaml_path.resolve(), flush=True)

    if not yaml_path.exists():
        raise FileNotFoundError(
            f"Dataset YAML not found: {yaml_path}"
        )

    print("Loading YOLO26s segmentation model...", flush=True)

    model = YOLO("yolo26s-seg.pt")

    print("Model task:", model.task, flush=True)

    assert model.task == "segment", "Wrong YOLO task!"

    print("Starting training...", flush=True)

    results = model.train(
        data=str(yaml_path),
        epochs=100,
        imgsz=640,
        batch=8,
        device=0,
        workers=4,
        project="runs/segment",
        name="archmind_wall_seg",
        exist_ok=True,
        verbose=True
    )

    print("Training completed!", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
