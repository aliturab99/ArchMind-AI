# # from pathlib import Path
# # from ultralytics import YOLO

# # path = Path().cwd()
# # print(path)
# # model = YOLO(
# #     f"{path}/runs/detect/train-10/weights/best.pt"
# # )

# # results = model.predict(
# #     source="./outputs/055bcddf/plan_arch.png",
# #     imgsz=640,
# #     conf=0.25,
# #     save=True
# # )

# # print("Inference completed!")


# from ultralytics import YOLO
# from pathlib import Path


# def main():
#     model_path = (
#         r"runs/segment/runs/segment/archmind_wall_seg/weights/best.pt"
#     )

#     data_yaml = "floor-plan-segmentation-clean/data-seg.yaml"

#     model = YOLO(model_path)

#     print("\nStarting TEST dataset evaluation...\n")

#     metrics = model.val(
#         data=data_yaml,
#         split="test",
#         imgsz=640,
#         batch=4,
#         device=0,
#         workers=0,  # Important: disable multiprocessing
#         plots=True,
#         project="runs/segment",
#         name="archmind_test_evaluation",
#         exist_ok=True
#     )

#     print("\nTEST EVALUATION COMPLETED")
#     print(metrics)


# if __name__ == "__main__":
#     main()



from ultralytics import YOLO

MODEL_PATH = (
    r"runs/segment/runs/segment/archmind_wall_seg/"
    r"weights/best.pt"
)

TEST_IMAGES = (
    r"floor-plan-segmentation-clean/test/images"
)

model = YOLO(MODEL_PATH)

model.predict(
    source="./outputs/60c59930/plan_arch.png",
    imgsz=640,
    conf=0.25,
    iou=0.5,
    device=0,
    retina_masks=True,
    save=True,
    save_txt=True,
    workers=0,
    project="runs/segment",
    name="archmind_test_predictions",
    exist_ok=True
)

print("Test predictions generated.")
