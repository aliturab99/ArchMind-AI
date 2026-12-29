from math import isclose, sqrt
from itertools import product
import re
from typing import Any

from shapely.geometry import LineString, Polygon

from schemas.requirementsSchema import (
    FloorPlanRequirements,
    KitchenStyle,
    PlotPoint,
    RoomRequirement,
    RoomType,
    SpatialConstraint,
)


DEFAULT_ROOM_SIZES_SQFT = {
    "bedroom": 120,
    "master bedroom": 150,
    "bath": 40,
    "kitchen": 100,
    "living": 180,
    "laundry": 40,
    "staircase": 36,
    "dining": 100,
}
FT_TO_METRES = 0.3048
LENGTH_UNIT_FACTORS_TO_FEET = {
    "feet": 1, "foot": 1, "ft": 1,
    "meter": 3.280839895, "meters": 3.280839895,
    "metre": 3.280839895, "metres": 3.280839895, "m": 3.280839895,
    "centimeter": 0.03280839895, "centimeters": 0.03280839895,
    "centimetre": 0.03280839895, "centimetres": 0.03280839895,
    "cm": 0.03280839895,
    "inch": 1 / 12, "inches": 1 / 12, "in": 1 / 12,
    "yard": 3, "yards": 3, "yd": 3,
}
LENGTH_UNIT_PATTERN = (
    r"feet|foot|ft|meters?|metres?|m|centimeters?|centimetres?|cm|inches?|in|yards?|yd"
)

CLARIFICATION_QUESTIONS = {
    "plot_dimensions": (
        "Describe the plot dimensions in any format (for example, width × depth, side lengths "
        "with offsets, or ordered corner coordinates). For an irregular plot, identify the "
        "front/street edge and include enough offsets, turn directions, or angles to locate "
        "every corner. For an orthogonal plot, provide every side length and each edge direction "
        "in perimeter order from the front/street edge. For a non-orthogonal plot, provide "
        "ordered corner coordinates or enough offsets/angles."
    ),
    "plot_area_sqft": "What is the total plot area in square feet, and does it match the plot dimensions?",
    "entrance_facing": "Which direction does the main entrance face: north, south, east, or west?",
    "rooms": "Which rooms do you need, and how many of each?",
    "architectural_style": "What architectural style would you like?",
    "budget_tier": "What is your budget tier: economy, standard, or luxury?",
    "additional_details": "Could you clarify the incomplete or conflicting details in your request?",
}


def _room_type_value(room_type: Any) -> str:
    return str(getattr(room_type, "value", room_type))


def normalize_missing_fields(missing_fields: list[str]) -> list[str]:
    normalized = []
    seen = set()
    for field in missing_fields:
        value = str(field).strip().lower()
        if value in CLARIFICATION_QUESTIONS:
            key = value
        elif "entrance" in value or "facing" in value:
            key = "entrance_facing"
        elif "budget" in value:
            key = "budget_tier"
        elif "style" in value:
            key = "architectural_style"
        elif "room" in value:
            key = "rooms"
        elif "area" in value or "marla" in value or "dimension" in value:
            key = "plot_area_sqft"
        elif "plot" in value or "width" in value or "length" in value:
            key = "plot_dimensions"
        else:
            key = "additional_details"
        if key not in seen:
            normalized.append(key)
            seen.add(key)
    return normalized


def clarification_questions(missing_fields: list[str]) -> list[str]:
    questions = []
    seen = set()
    for field in normalize_missing_fields(missing_fields):
        question = CLARIFICATION_QUESTIONS[field]
        if question not in seen:
            questions.append(question)
            seen.add(question)
    return questions


def _default_size_key(room: RoomRequirement | dict[str, Any]) -> str | None:
    if isinstance(room, RoomRequirement):
        room_type = room.room_type.value
        is_master = room.is_master
    else:
        room_type = _room_type_value(room["room_type"])
        is_master = room.get("is_master", False)

    if room_type == "bedroom" and is_master:
        return "master bedroom"
    aliases = {
        "bathroom": "bath",
        "living_room": "living",
    }
    key = aliases.get(room_type, room_type)
    return key if key in DEFAULT_ROOM_SIZES_SQFT else None


def _legacy_default_ids(defaults_added: list[str]) -> set[str]:
    defaults = set()
    for item in defaults_added:
        value = item.strip().lower()
        if value == "living" or ("living room" in value and "default" in value):
            defaults.add("living")
        elif value == "bath_common" or ("common bath" in value and "default" in value):
            defaults.add("bath_common")
    return defaults


def default_room_summary_lines(requirements: FloorPlanRequirements) -> list[str]:
    rooms_by_id = {room.id: room for room in requirements.rooms}
    lines = []
    for room_id in requirements.defaults_added:
        room = rooms_by_id.get(room_id)
        if room is None:
            continue
        if room.room_type in {RoomType.LIVING, RoomType.LIVING_ROOM}:
            lines.append("A living room was added by default; you can remove it.")
        elif room.room_type in {RoomType.BATH, RoomType.BATHROOM}:
            lines.append("A common bath was added by default; you can remove it.")
    return lines


def _unique_id(base: str, used: set[str]) -> str:
    candidate = base
    suffix = 2
    while not candidate or candidate in used:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _assign_room_ids(rooms: list[RoomRequirement]) -> None:
    used: set[str] = set()
    bedrooms = [room for room in rooms if room.room_type == RoomType.BEDROOM]
    has_master = any(room.is_master for room in bedrooms)
    next_bedroom_number = 2 if has_master else 1
    master_assigned = False

    for bedroom in bedrooms:
        bedroom_id = bedroom.id.strip()
        if bedroom_id and bedroom_id not in used:
            bedroom.id = bedroom_id
            used.add(bedroom_id)
            if bedroom.is_master:
                master_assigned = True
            continue
        if bedroom.is_master and not master_assigned:
            base = "bed_master"
            master_assigned = True
        else:
            base = f"bed_{next_bedroom_number}"
            next_bedroom_number += 1
        bedroom.id = _unique_id(base, used)

    for room in rooms:
        if room.room_type == RoomType.BEDROOM:
            continue
        room_id = room.id.strip()
        if room_id and room_id not in used:
            room.id = room_id
            used.add(room_id)
            continue
        room_type = room.room_type.value
        if room_type in {"bath", "bathroom"}:
            if room.attached_to:
                host_suffix = room.attached_to.removeprefix("bed_")
                base = f"bath_{host_suffix}"
            elif room.notes and "common bath" in room.notes.lower():
                base = "bath_common"
            else:
                base = "bath"
        else:
            base = {
                "kitchen": "kitchen",
                "living": "living",
                "living_room": "living",
                "laundry": "laundry",
                "staircase": "staircase",
                "dining": "dining",
                "drawing_room": "drawing",
                "garage": "garage",
                "balcony": "balcony",
                "study": "study",
                "store": "store",
                "entrance": "entrance",
            }.get(room_type, room_type)
        room.id = _unique_id(base, used)


def _expand_rooms(rooms: list[RoomRequirement]) -> list[RoomRequirement]:
    expanded = []
    for room in rooms:
        for index in range(room.count):
            copy = room.model_copy(deep=True)
            copy.count = 1
            if index:
                copy.id = ""
            expanded.append(copy)
    return expanded


def _constraint_reference(reference: str | None, rooms: list[RoomRequirement]) -> str | None:
    if reference is None:
        return None
    room_ids = {room.id for room in rooms}
    if reference in room_ids:
        return reference

    reference_value = _room_type_value(reference)
    aliases = {"bathroom": "bath", "living_room": "living"}
    reference_value = aliases.get(reference_value, reference_value)
    matches = [
        room for room in rooms
        if aliases.get(room.room_type.value, room.room_type.value) == reference_value
    ]
    if reference_value == "bedroom":
        matches.sort(key=lambda room: not room.is_master)
    return matches[0].id if matches else reference


def _generated_constraints(requirements: FloorPlanRequirements) -> list[SpatialConstraint]:
    rooms = requirements.rooms
    bedrooms = [room for room in rooms if room.room_type == RoomType.BEDROOM]
    baths = [room for room in rooms if room.room_type in {RoomType.BATH, RoomType.BATHROOM}]
    kitchens = [room for room in rooms if room.room_type == RoomType.KITCHEN]
    laundries = [room for room in rooms if room.room_type == RoomType.LAUNDRY]
    livings = [room for room in rooms if room.room_type in {RoomType.LIVING, RoomType.LIVING_ROOM}]
    generated = []

    bedroom_by_id = {room.id: room for room in bedrooms}
    for bath in baths:
        if bath.attached_to in bedroom_by_id:
            generated.append(
                SpatialConstraint(
                    room_a=bath.id,
                    relation="adjacent_to",
                    room_b=bath.attached_to,
                )
            )

    open_kitchens = [
        kitchen for kitchen in kitchens
        if requirements.kitchen_style == KitchenStyle.OPEN
        or (kitchen.notes and "open" in kitchen.notes.lower())
    ]
    for kitchen in open_kitchens:
        for living in livings:
            generated.append(
                SpatialConstraint(room_a=kitchen.id, relation="open_to", room_b=living.id)
            )

    for laundry in laundries:
        for kitchen in kitchens:
            generated.append(
                SpatialConstraint(room_a=laundry.id, relation="adjacent_to", room_b=kitchen.id)
            )

    if requirements.entrance_facing is not None:
        for living in livings:
            generated.append(
                SpatialConstraint(
                    room_a=living.id,
                    relation="located_at",
                    target_direction=requirements.entrance_facing,
                )
            )
    return generated


def _constraint_key(constraint: SpatialConstraint) -> tuple[Any, ...]:
    return (
        constraint.room_a,
        constraint.relation,
        constraint.room_b,
        constraint.target_direction,
        constraint.plot_side,
    )


def _normalize_constraints(requirements: FloorPlanRequirements) -> None:
    normalized = []
    for constraint in requirements.constraints:
        normalized.append(
            SpatialConstraint(
                room_a=_constraint_reference(constraint.room_a, requirements.rooms) or "",
                relation=constraint.relation,
                room_b=_constraint_reference(constraint.room_b, requirements.rooms),
                target_direction=constraint.target_direction,
                plot_side=constraint.plot_side,
            )
        )

    seen = {_constraint_key(constraint) for constraint in normalized}
    for constraint in _generated_constraints(requirements):
        key = _constraint_key(constraint)
        if key not in seen:
            normalized.append(constraint)
            seen.add(key)
    requirements.constraints = normalized


def add_default_rooms(requirements: FloorPlanRequirements) -> FloorPlanRequirements:
    """Add implicit rooms and deterministically normalize rooms and constraints."""
    legacy_defaults = _legacy_default_ids(requirements.defaults_added)
    rooms = _expand_rooms(requirements.rooms)

    if "bath_common" in legacy_defaults:
        rooms = [
            room for room in rooms
            if not (
                room.room_type in {RoomType.BATH, RoomType.BATHROOM}
                and (room.id == "bath_common" or (room.notes and "common bath" in room.notes.lower()))
            )
        ]
    rooms = [
        room for room in rooms
        if not (room.room_type in {RoomType.BATH, RoomType.BATHROOM} and room.attached_to)
    ]

    living_excluded = any("living" in exclusion.lower() for exclusion in requirements.exclusions)
    if living_excluded and "living" in legacy_defaults:
        rooms = [room for room in rooms if room.id != "living"]
    existing_livings = [
        room for room in rooms
        if room.room_type in {RoomType.LIVING, RoomType.LIVING_ROOM}
    ]
    auto_living = existing_livings[0] if existing_livings and "living" in legacy_defaults else None
    if not existing_livings and not living_excluded:
        auto_living = RoomRequirement(room_type=RoomType.LIVING)
        rooms.append(auto_living)

    bedrooms = [room for room in rooms if room.room_type == RoomType.BEDROOM]
    standalone_baths = [
        room for room in rooms
        if room.room_type in {RoomType.BATH, RoomType.BATHROOM} and not room.attached_to
    ]
    common_bath_excluded = any("common bath" in exclusion.lower() for exclusion in requirements.exclusions)
    auto_common_bath = None
    if sum(room.count for room in bedrooms) >= 3 and not standalone_baths and not common_bath_excluded:
        auto_common_bath = RoomRequirement(room_type=RoomType.BATH, notes="common bath")
        rooms.append(auto_common_bath)

    if requirements.floors == 1:
        for room in rooms:
            if room.floor is None:
                room.floor = 1
            if room.room_type == RoomType.STAIRCASE:
                room.notes = "roof access"

    if requirements.covered_area_per_floor_sqft is None and requirements.plot_area_sqft is not None:
        requirements.covered_area_per_floor_sqft = requirements.plot_area_sqft
        if "no setbacks assumed" not in requirements.assumptions:
            requirements.assumptions.append("no setbacks assumed")
    elif (
        requirements.covered_area_per_floor_sqft is not None
        and requirements.covered_area_per_floor_sqft != requirements.plot_area_sqft
    ):
        requirements.assumptions = [
            assumption for assumption in requirements.assumptions
            if assumption != "no setbacks assumed"
        ]

    _assign_room_ids(rooms)
    bedrooms = [room for room in rooms if room.room_type == RoomType.BEDROOM]
    attached_baths = [
        RoomRequirement(
            room_type=RoomType.BATH,
            floor=bedroom.floor,
            attached_to=bedroom.id,
        )
        for bedroom in bedrooms
        if bedroom.attached_bath
    ]
    rooms.extend(attached_baths)
    _assign_room_ids(rooms)
    requirements.rooms = rooms

    defaults = []
    if auto_living is not None:
        defaults.append(auto_living.id)
    if auto_common_bath is not None:
        defaults.append(auto_common_bath.id)
    requirements.defaults_added = sorted(set(defaults))

    _normalize_constraints(requirements)
    return requirements


def apply_default_sizes(requirements: FloorPlanRequirements) -> FloorPlanRequirements:
    """Fill unset room areas using the editable DEFAULT_ROOM_SIZES_SQFT table."""
    for room in requirements.rooms:
        if room.min_area_sqft is None:
            size_key = _default_size_key(room)
            if size_key is not None:
                room.min_area_sqft = DEFAULT_ROOM_SIZES_SQFT[size_key]
    return requirements


def reconcile_plot_area(requirements: FloorPlanRequirements) -> FloorPlanRequirements:
    """Derive plot area and bounding dimensions from the plot geometry."""
    generated_from_side_lengths = (
        requirements.plot_outline_ft is None
        and requirements.plot_shape == "irregular"
        and bool(requirements.plot_side_lengths_ft)
    )
    generated_from_trapezoid = (
        requirements.plot_outline_ft is None
        and requirements.plot_shape == "irregular"
        and requirements.plot_trapezoid_ft is not None
    )
    if requirements.plot_outline_ft is not None or requirements.plot_shape == "irregular":
        points = plot_outline_points(requirements)
        if not is_valid_plot_outline(points):
            return requirements

        polygon = Polygon(points)
        min_x, min_y, max_x, max_y = polygon.bounds
        requirements.plot_outline_ft = [
            PlotPoint(x_ft=x, y_ft=y) for x, y in points
        ]
        if generated_from_side_lengths:
            shape_name = requirements.plot_shape_description or "orthogonal"
            assumption = (
                f"{shape_name.capitalize()} side lengths interpreted in listed order "
                "from the front/street edge."
            )
            if assumption not in requirements.assumptions:
                requirements.assumptions.append(assumption)
        if generated_from_trapezoid:
            assumption = "Trapezoid corners derived from the front/rear widths and both side lengths."
            if assumption not in requirements.assumptions:
                requirements.assumptions.append(assumption)
        requirements.plot_width_ft = max_x - min_x
        requirements.plot_length_ft = max_y - min_y
        requirements.plot_area_sqft = polygon.area
        requirements.missing_critical_info = [
            field for field in normalize_missing_fields(requirements.missing_critical_info)
            if field not in {"plot_area_sqft", "plot_dimensions"}
        ]
        requirements.plot_shape = (
            "rectangle"
            if polygon.area >= (max_x - min_x) * (max_y - min_y) - 1e-6
            else "irregular"
        )
        return requirements

    if requirements.plot_shape != "rectangle":
        return requirements

    if (
        requirements.plot_width_ft is not None
        and requirements.plot_length_ft is not None
        and requirements.plot_width_ft > 0
        and requirements.plot_length_ft > 0
    ):
        requirements.plot_outline_ft = [
            PlotPoint(x_ft=0, y_ft=0),
            PlotPoint(x_ft=requirements.plot_width_ft, y_ft=0),
            PlotPoint(x_ft=requirements.plot_width_ft, y_ft=requirements.plot_length_ft),
            PlotPoint(x_ft=0, y_ft=requirements.plot_length_ft),
        ]
        requirements.plot_shape = "rectangle"
        requirements.plot_area_sqft = requirements.plot_width_ft * requirements.plot_length_ft
        requirements.missing_critical_info = [
            field for field in normalize_missing_fields(requirements.missing_critical_info)
            if field not in {"plot_area_sqft", "plot_dimensions"}
        ]
    return requirements


def plot_outline_points(
    requirements: FloorPlanRequirements | dict[str, Any],
) -> list[tuple[float, float]]:
    """Return ordered plot corners in feet, deriving a rectangle only from known dimensions."""
    data = (
        requirements.model_dump(mode="python")
        if isinstance(requirements, FloorPlanRequirements)
        else requirements
    )
    outline = data.get("plot_outline_ft")
    if outline:
        points = [
            (point.x_ft, point.y_ft)
            if isinstance(point, PlotPoint)
            else (point["x_ft"], point["y_ft"])
            for point in outline
        ]
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        return points

    if outline is not None and data.get("plot_shape") != "irregular":
        return []

    if data.get("plot_shape") == "irregular":
        trapezoid = data.get("plot_trapezoid_ft")
        if trapezoid:
            return _trapezoid_outline(trapezoid)
        return _orthogonal_plot_outline(
            data.get("plot_side_lengths_ft") or [],
            data.get("plot_shape_description"),
            data.get("plot_edge_directions"),
        )

    if "plot_shape" in data and data["plot_shape"] != "rectangle":
        return []

    width, length = data.get("plot_width_ft"), data.get("plot_length_ft")
    if width is None or length is None or width <= 0 or length <= 0:
        return []
    return [(0, 0), (width, 0), (width, length), (0, length)]


def parse_trapezoid_dimensions(text: str) -> dict[str, float] | None:
    labels = {
        "front_width_ft": r"front\s+(?:width|side|edge)",
        "rear_width_ft": r"(?:rear|back)\s+(?:width|side|edge)",
        "left_side_ft": r"left\s+(?:side|edge)",
        "right_side_ft": r"right\s+(?:side|edge)",
    }
    dimensions = {}
    for line in text.splitlines():
        for key, label in labels.items():
            match = re.search(
                rf"\b{label}\s*:\s*(\d+(?:\.\d+)?)\s*({LENGTH_UNIT_PATTERN})\b",
                line,
                re.IGNORECASE,
            )
            if match:
                factor = LENGTH_UNIT_FACTORS_TO_FEET[match.group(2).lower()]
                dimensions[key] = float(match.group(1)) * factor
    return dimensions if len(dimensions) == len(labels) else None


def parse_rectangular_plot_dimensions(text: str) -> tuple[float, float] | None:
    """Parse a common width-by-depth plot measurement and normalize it to feet."""
    unit = rf"(?:{LENGTH_UNIT_PATTERN})"
    pattern = re.compile(
        rf"(?<![\d.])(\d+(?:\.\d+)?)\s*({unit})?\s*"
        rf"(?:wide|long|deep)?\s*"
        rf"(?:x|×|\*|by)\s*"
        rf"(\d+(?:\.\d+)?)\s*({unit})?\s*(?:wide|long|deep)?\b",
        re.IGNORECASE,
    )
    room_terms = re.compile(
        r"\b(?:rooms?|bedrooms?|bathrooms?|kitchens?|living|dining|laundry|garage)\b",
        re.IGNORECASE,
    )
    plot_terms = re.compile(r"\b(?:plot|lot|land|site)\b", re.IGNORECASE)

    for match in pattern.finditer(text):
        first_value, first_unit, second_value, second_unit = match.groups()
        if not first_unit and not second_unit:
            continue

        # A leading pair such as "30 x 40 ft" is a common plot-size reply.
        # Skip measurements introduced as room sizes unless the pair itself is
        # explicitly identified as the plot dimensions.
        segment_start = max(
            text.rfind(separator, 0, match.start()) for separator in (",", ";", "\n")
        ) + 1
        context = text[segment_start:match.start()]
        if room_terms.search(context) and not plot_terms.search(context):
            continue
        if not plot_terms.search(context) and match.start() > segment_start:
            continue

        first_unit = first_unit or second_unit
        second_unit = second_unit or first_unit
        width = float(first_value) * LENGTH_UNIT_FACTORS_TO_FEET[first_unit.lower()]
        depth = float(second_value) * LENGTH_UNIT_FACTORS_TO_FEET[second_unit.lower()]
        return width, depth

    plot_label_only = room_terms.search(text) is not None
    label_prefix = r"plot\s+" if plot_label_only else r"(?:plot\s+)?"
    width_pattern = re.compile(
        rf"\b{label_prefix}(?:width|frontage)\s*(?:is|:|=)?\s*"
        rf"(\d+(?:\.\d+)?)\s*({unit})\b",
        re.IGNORECASE,
    )
    depth_pattern = re.compile(
        rf"\b{label_prefix}(?:depth|length)\s*(?:is|:|=)?\s*"
        rf"(\d+(?:\.\d+)?)\s*({unit})\b",
        re.IGNORECASE,
    )
    width_match = width_pattern.search(text)
    depth_match = depth_pattern.search(text)
    if width_match and depth_match:
        width = float(width_match.group(1)) * LENGTH_UNIT_FACTORS_TO_FEET[
            width_match.group(2).lower()
        ]
        depth = float(depth_match.group(1)) * LENGTH_UNIT_FACTORS_TO_FEET[
            depth_match.group(2).lower()
        ]
        return width, depth
    return None


def _trapezoid_outline(dimensions: dict[str, Any]) -> list[tuple[float, float]]:
    """Derive ordered corners from parallel front/rear widths and the two side lengths."""
    front = dimensions["front_width_ft"]
    rear = dimensions["rear_width_ft"]
    left = dimensions["left_side_ft"]
    right = dimensions["right_side_ft"]
    base_difference = front - rear
    if isclose(base_difference, 0, abs_tol=1e-6):
        return []

    left_offset = (
        left**2 - right**2 + base_difference**2
    ) / (2 * base_difference)
    height_squared = left**2 - left_offset**2
    if height_squared <= 0:
        return []
    height = sqrt(height_squared)
    points = [
        (0, 0),
        (front, 0),
        (left_offset + rear, height),
        (left_offset, height),
    ]
    return points if is_valid_plot_outline(points) else []


def parse_ordered_plot_side_lengths(text: str) -> list[float] | None:
    """Parse ordered orthogonal-boundary side lengths from a labeled dimensions line."""
    match = re.search(
        r"(?i)\b(?:(?:plot\s+)?(?:dimensions?|side\s+lengths?|boundary\s+lengths?))"
        r"\s*:\s*([^\r\n]+)",
        text,
    )
    if not match:
        return None

    values_text = match.group(1)
    values = re.findall(r"\d+(?:\.\d+)?", values_text)
    units = re.findall(
        rf"\b({LENGTH_UNIT_PATTERN})\b",
        values_text,
        flags=re.IGNORECASE,
    )
    if len(values) < 4 or len(values) % 2 or not units:
        return None

    factors = {LENGTH_UNIT_FACTORS_TO_FEET[unit.lower()] for unit in units}
    if len(factors) != 1:
        return None
    factor = factors.pop()
    return [float(value) * factor for value in values]


def _orthogonal_plot_outline(
    side_lengths: list[float],
    shape_description: str | None = None,
    edge_directions: list[str] | None = None,
) -> list[tuple[float, float]]:
    """Build an orthogonal polygon from ordered sides and, when present, their directions."""
    if (
        len(side_lengths) < 4
        or len(side_lengths) % 2
        or any(length <= 0 for length in side_lengths)
    ):
        return []

    if edge_directions is not None:
        if len(edge_directions) != len(side_lengths) or edge_directions[0] != "front":
            return []
        vectors = {
            "front": (1, 0),
            "inward": (0, 1),
            "back": (-1, 0),
            "outward": (0, -1),
        }
        points = [(0.0, 0.0)]
        x = y = 0.0
        for length, direction in zip(side_lengths, edge_directions):
            vector = vectors.get(direction)
            if vector is None:
                return []
            x += vector[0] * length
            y += vector[1] * length
            points.append((x, y))
        if not isclose(x, 0, abs_tol=0.01) or not isclose(y, 0, abs_tol=0.01):
            return []
        outline = [(round(x, 6), round(y, 6)) for x, y in points[:-1]]
        return outline if is_valid_plot_outline(outline) else []

    if len(side_lengths) > 16:
        return []

    def closing_directions(indices: range) -> list[dict[int, int]]:
        options = []
        remaining = list(indices)[1:]
        for signs in product((-1, 1), repeat=len(remaining)):
            directions = {indices.start: 1}
            directions.update(zip(remaining, signs))
            if isclose(
                sum(directions[index] * side_lengths[index] for index in indices),
                0,
                rel_tol=0,
                abs_tol=0.01,
            ):
                options.append(directions)
        return options

    horizontal_options = closing_directions(range(0, len(side_lengths), 2))
    vertical_options = closing_directions(range(1, len(side_lengths), 2))
    candidates = []
    for horizontal, vertical in product(horizontal_options, vertical_options):
        directions = horizontal | vertical
        points = [(0.0, 0.0)]
        x = y = 0.0
        for index, length in enumerate(side_lengths):
            if index % 2:
                y += directions[index] * length
            else:
                x += directions[index] * length
            points.append((x, y))
        if not isclose(x, 0, abs_tol=0.01) or not isclose(y, 0, abs_tol=0.01):
            continue
        outline = [(round(x, 6), round(y, 6)) for x, y in points[:-1]]
        if is_valid_plot_outline(outline):
            candidates.append(outline)

    shape = (shape_description or "").lower().replace("-", " ").strip()
    if shape.startswith("u "):
        candidates = [points for points in candidates if _opens_as_u_at_back(points)]
    elif shape.startswith("l "):
        candidates = [points for points in candidates if _reflex_corner_count(points) == 1]

    return candidates[0] if len(candidates) == 1 else []


def _reflex_corner_count(points: list[tuple[float, float]]) -> int:
    signed_area = sum(
        points[index][0] * points[(index + 1) % len(points)][1]
        - points[(index + 1) % len(points)][0] * points[index][1]
        for index in range(len(points))
    )
    orientation = 1 if signed_area > 0 else -1
    reflex_count = 0
    for index, current in enumerate(points):
        previous = points[index - 1]
        following = points[(index + 1) % len(points)]
        cross = (
            (current[0] - previous[0]) * (following[1] - current[1])
            - (current[1] - previous[1]) * (following[0] - current[0])
        )
        if cross * orientation < -1e-8:
            reflex_count += 1
    return reflex_count


def _opens_as_u_at_back(points: list[tuple[float, float]]) -> bool:
    polygon = Polygon(points)
    min_x, _, max_x, max_y = polygon.bounds
    y = max_y - max((max_y - polygon.bounds[1]) * 1e-6, 1e-6)
    section = polygon.intersection(LineString([(min_x - 1, y), (max_x + 1, y)]))
    components = getattr(section, "geoms", (section,))
    return sum(
        1 for component in components
        if component.geom_type == "LineString" and component.length > 1e-6
    ) == 2


def is_valid_plot_outline(points: list[tuple[float, float]]) -> bool:
    if len(points) < 3 or len(set(points)) < 3:
        return False
    if any(point == points[(index + 1) % len(points)] for index, point in enumerate(points)):
        return False
    polygon = Polygon(points)
    return polygon.is_valid and polygon.area > 0


def build_plot_environment(requirements: dict[str, Any]) -> tuple[dict[str, Any], float]:
    """Convert plot corners in feet into the 256-grid geometry used by the layout model."""
    points = plot_outline_points(requirements)
    if not is_valid_plot_outline(points):
        raise ValueError("Provide plot dimensions or a valid ordered plot outline in feet.")

    shell = Polygon(points)
    min_x, min_y, max_x, max_y = shell.bounds
    width_m, depth_m = (max_x - min_x) * FT_TO_METRES, (max_y - min_y) * FT_TO_METRES
    scale = 255 / max(width_m, depth_m)

    def quantize(point: tuple[float, float]) -> tuple[int, int]:
        return tuple(
            round((coordinate - origin) * FT_TO_METRES * scale)
            for coordinate, origin in zip(point, (min_x, min_y))
        )

    outline = [quantize(point) for point in points]
    if not is_valid_plot_outline(outline):
        raise ValueError("The plot corners are too close together for the layout model's coordinate grid.")
    bounding_area = (max_x - min_x) * (max_y - min_y)
    is_irregular = (
        requirements.get("plot_outline_ft") is not None
        and shell.area < bounding_area - 1e-6
    )
    if is_irregular:
        front_left, front_right = outline[:2]
        door = tuple(
            round(start + 0.3 * (end - start))
            for start, end in zip(front_left, front_right)
        )
    else:
        width, depth = round(width_m * scale), round(depth_m * scale)
        door = {
            "south": (0.3 * width, depth),
            "north": (0.3 * width, 0),
            "east": (width, 0.5 * depth),
            "west": (0, 0.5 * depth),
        }.get(requirements.get("entrance_facing"), (0.3 * width, depth))

    environment = {
        "id": 0,
        "door": tuple(map(round, door)),
        "outline": outline,
        "rooms": [],
    }
    return environment, scale


def validate_requirements(requirements: FloorPlanRequirements | dict[str, Any]) -> list[str]:
    """Return deterministic validation errors without making an LLM call."""
    data = (
        requirements.model_dump(mode="python")
        if isinstance(requirements, FloorPlanRequirements)
        else requirements
    )
    errors = []

    facing = data.get("entrance_facing")
    facing_value = _room_type_value(facing)
    if facing is not None and facing_value not in {"north", "south", "east", "west"}:
        errors.append("Entrance facing must be one of north, south, east, or west.")

    plot_area = data.get("plot_area_sqft")
    width = data.get("plot_width_ft")
    length = data.get("plot_length_ft")
    outline_data = data.get("plot_outline_ft")
    outline_points = plot_outline_points(data)
    outline_polygon = Polygon(outline_points) if outline_points else None
    if outline_data is not None and not is_valid_plot_outline(outline_points):
        errors.append(
            "Plot outline must have at least 3 distinct corners and form a valid, non-self-intersecting shape."
        )
    elif data.get("plot_shape") == "irregular" and not outline_points:
        if data.get("plot_trapezoid_ft"):
            errors.append(
                "The trapezoid widths and side lengths do not define a valid plot; verify the measurements."
            )
        elif data.get("plot_side_lengths_ft"):
            errors.append(
                "Ordered orthogonal plot sides and directions must close; provide one direction "
                "per side or ordered corner coordinates if the outline remains ambiguous."
            )
        else:
            errors.append("An irregular plot requires ordered corner coordinates.")
    if (width is not None and width <= 0) or (length is not None and length <= 0):
        errors.append("Plot width and depth must be greater than zero.")
    if (
        not outline_points
        and plot_area is not None
        and width is not None
        and length is not None
    ):
        calculated_area = width * length
        if not isclose(plot_area, calculated_area, rel_tol=0, abs_tol=0.01):
            errors.append(
                f"Plot area mismatch: {plot_area:g} sq ft does not equal "
                f"width × length ({width:g} × {length:g} = {calculated_area:g} sq ft)."
            )

    if outline_polygon is not None and outline_polygon.is_valid and outline_polygon.area > 0:
        plot_area = outline_polygon.area

    if plot_area is not None:
        estimated_room_area = 0.0
        for room in data.get("rooms", []):
            if isinstance(room, RoomRequirement):
                room_data = room.model_dump(mode="python")
            else:
                room_data = room
            area = room_data.get("min_area_sqft")
            if area is None:
                size_key = _default_size_key(room_data)
                area = DEFAULT_ROOM_SIZES_SQFT.get(size_key) if size_key else None
            if area is not None:
                estimated_room_area += area * room_data.get("count", 1)

        if estimated_room_area >= plot_area * 0.85:
            errors.append(
                f"Plot too small: estimated room areas total {estimated_room_area:g} sq ft, "
                f"which must be less than 85% of the {plot_area:g} sq ft plot. "
                "Tell me what to remove or reduce."
            )

    return errors
