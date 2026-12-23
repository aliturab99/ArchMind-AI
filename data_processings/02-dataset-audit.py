
from pathlib import Path
import json
import math
from collections import Counter


# ==================== CONFIGURATION ====================

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "raw_cubicasa"

SPLITS = {
    "train": RAW_DIR / "train.jsonl",
    "val": RAW_DIR / "val.jsonl",
    "test": RAW_DIR / "test.jsonl",
}


# ==================== LOAD DATASET ====================

def load_dataset():
    """Load all CubiCasa5K JSONL splits."""
    datasets = {}
    
    for split, path in SPLITS.items():
        if not path.exists():
            print(f"[WARNING] Missing dataset: {path}")
            continue
        with open(path, "r", encoding="utf-8") as file:
            datasets[split] = [
                json.loads(line)
                for line in file
                if line.strip()
            ]
        print(f"{split}: {len(datasets[split])} floor plans")
    return datasets

# ==================== GEOMETRY VALIDATION ====================
def polygon_area(points):
    """Calculate polygon area using the shoelace formula."""
    area = 0.0
    for i in range(len(points)):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % len(points)]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2


def valid_point(point):
    """Check whether a point contains valid finite coordinates."""
    return (
        isinstance(point, list)
        and len(point) == 2
        and all(
            isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
            for v in point
        )
    )


# ==================== SAMPLE AUDIT ====================
def audit_sample(sample):
    """Validate room polygons, walls, and openings."""
    gt = sample.get("gt", {})
    rooms = gt.get("rooms", [])
    walls = gt.get("walls", [])
    issues = Counter()
    # Validate wall IDs
    wall_ids = [wall.get("id") for wall in walls]
    wall_id_set = set(wall_ids)

    if len(wall_ids) != len(wall_id_set):
        issues["duplicate_wall_ids"] += 1

    # Validate room geometry and wall references
    for room in rooms:
        polygon = room.get("polygon", [])
        
        if not isinstance(polygon, list) or len(polygon) < 3:
            issues["invalid_polygon_structure"] += 1
            continue

        if not all(valid_point(point) for point in polygon):
            issues["invalid_polygon_coordinates"] += 1
            continue

        if polygon_area(polygon) <= 0:
            issues["zero_area_polygons"] += 1

        for wall_id in room.get("walls", []):
            if wall_id not in wall_id_set:
                issues["missing_wall_references"] += 1

    # Validate walls and openings
    for wall in walls:
        if not valid_point(wall.get("start")):
            issues["invalid_wall_start"] += 1

        if not valid_point(wall.get("end")):
            issues["invalid_wall_end"] += 1

        thickness = wall.get("thickness")

        if (
            not isinstance(thickness, (int, float))
            or isinstance(thickness, bool)
            or not math.isfinite(thickness)
            or thickness <= 0
        ):
            issues["invalid_wall_thickness"] += 1

        openings = wall.get("openings", [])

        if not isinstance(openings, list):
            issues["invalid_openings_structure"] += 1
            continue

        for opening in openings:
            if not isinstance(opening, dict):
                issues["invalid_opening_structure"] += 1
                continue
            if not valid_point(opening.get("center")):
                issues["invalid_opening_center"] += 1
            width = opening.get("width")

            if (
                not isinstance(width, (int, float))
                or isinstance(width, bool)
                or not math.isfinite(width)
                or width <= 0
            ):
                issues["invalid_opening_width"] += 1
    return issues


# ==================== DATASET STATISTICS ====================
def dataset_statistics(samples):
    """Calculate basic dataset statistics."""
    room_labels = Counter()
    total_rooms = 0
    total_walls = 0

    for sample in samples:
        gt = sample.get("gt", {})
        rooms = gt.get("rooms", [])
        walls = gt.get("walls", [])
        total_rooms += len(rooms)
        total_walls += len(walls)

        for room in rooms:
            room_labels[room.get("label", "missing")] += 1

    return {
        "total_plans": len(samples),
        "total_rooms": total_rooms,
        "total_walls": total_walls,
        "room_labels": dict(room_labels),
    }


# ==================== SPLIT AUDIT ====================
def audit_dataset(split, samples):
    """Run geometry validation on an entire dataset split."""
    total_issues = Counter()
    affected_samples = 0

    for sample in samples:
        issues = audit_sample(sample)
        if issues:
            affected_samples += 1
            total_issues.update(issues)

    statistics = dataset_statistics(samples)

    print(f"\n{'=' * 45}")
    print(f" {split.upper()} DATASET REPORT")
    print(f"{'=' * 45}")

    print("\nDataset Statistics:")
    print(f"Total plans: {statistics['total_plans']}")
    print(f"Total rooms: {statistics['total_rooms']}")
    print(f"Total walls: {statistics['total_walls']}")

    print("\nRoom Labels:")
    for label, count in statistics["room_labels"].items():
        print(f"  {label}: {count}")

    print("\nGeometry Audit:")
    print(f"Plans with issues: {affected_samples}")
    print(f"Total issue occurrences: {sum(total_issues.values())}")

    if total_issues:
        print("\nIssue Breakdown:")
        for issue, count in total_issues.most_common():
            print(f"  {issue}: {count}")
    else:
        print("No geometry issues found!")

    return {
        "split": split,
        "statistics": statistics,
        "affected_samples": affected_samples,
        "issues": dict(total_issues),
    }


# ==================== MAIN ====================
def main():
    print("\nLoading CubiCasa5K dataset...\n")
    datasets = load_dataset()
    if not datasets:
        raise FileNotFoundError(f"No JSONL dataset splits found in {RAW_DIR}")

    reports = []

    for split, samples in datasets.items():
        report = audit_dataset(split, samples)
        reports.append(report)

    print(f"\n{'=' * 45}")
    print(" DATASET AUDIT COMPLETED")
    print(f"{'=' * 45}")


if __name__ == "__main__":
    main()