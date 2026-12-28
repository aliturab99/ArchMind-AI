from roboflow import Roboflow

rf = Roboflow(api_key="6iE0PLo2qKInJXVnzd2J")

print("Loading public dataset...")

project = rf.workspace("testing-daidy").project("floor-plan-walls")

print("Downloading dataset version 1...")

dataset = project.version(1).download(
    "yolov8",
    location="./floor-plan-dataset"
)

print("Download complete!")
print("Location:", dataset.location)