
from pathlib import Path
import shutil
from collections import Counter

SOURCE = Path("floor-plan-dataset")
DEST = Path("floor-plan-segmentation-clean")

SPLITS = ["train", "valid", "test"]

IMAGE_EXTENSIONS = [
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
]


def is_segmentation(parts):
    if len(parts) < 7:
        return False

    if (len(parts) - 1) % 2 != 0:
        return False

    try:
        values = [float(x) for x in parts]
    except ValueError:
        return False

    # Class ID followed by normalized polygon coordinates
    coordinates = values[1:]

    if not all(0 <= x <= 1 for x in coordinates):
        return False

    return True


def find_image(image_dir, stem):
    for ext in IMAGE_EXTENSIONS:
        path = image_dir / f"{stem}{ext}"

        if path.exists():
            return path

    return None


def main():

    total = Counter()

    for split in SPLITS:

        label_dir = SOURCE / split / "labels"
        image_dir = SOURCE / split / "images"

        out_labels = DEST / split / "labels"
        out_images = DEST / split / "images"

        out_labels.mkdir(parents=True, exist_ok=True)
        out_images.mkdir(parents=True, exist_ok=True)

        if not label_dir.exists():
            print(f"Missing split: {split}")
            continue

        for label_file in label_dir.glob("*.txt"):

            rows = label_file.read_text().splitlines()

            segmentation_rows = []
            detection_count = 0
            invalid_count = 0

            for line in rows:

                parts = line.strip().split()

                if not parts:
                    continue

                if is_segmentation(parts):
                    segmentation_rows.append(line.strip())

                elif len(parts) == 5:
                    detection_count += 1

                else:
                    invalid_count += 1

            total["detection_removed"] += detection_count
            total["invalid"] += invalid_count

            # Exclude images without segmentation ground truth
            if not segmentation_rows:
                total["images_excluded"] += 1
                continue

            image = find_image(image_dir, label_file.stem)

            if image is None:
                print("Missing image:", label_file.stem)
                total["missing_images"] += 1
                continue

            shutil.copy2(
                image,
                out_images / image.name
            )

            (out_labels / label_file.name).write_text(
                "\n".join(segmentation_rows) + "\n"
            )

            total["images_kept"] += 1
            total["segmentation_rows"] += len(
                segmentation_rows
            )

        print(f"Finished: {split}")

    print("\n========== CLEANING REPORT ==========")

    for key, value in total.items():
        print(f"{key}: {value}")

    print("\nCleaned dataset:", DEST.resolve())


if __name__ == "__main__":
    main()
