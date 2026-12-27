from math import isclose
from typing import Any

from schemas.requirementsSchema import (
    FloorPlanRequirements,
    KitchenStyle,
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

CLARIFICATION_QUESTIONS = {
    "plot_dimensions": "What are the plot width and length in feet?",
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
    """Derive plot area from dimensions, which are the pipeline's plot geometry."""
    if requirements.plot_width_ft is not None and requirements.plot_length_ft is not None:
        requirements.plot_area_sqft = requirements.plot_width_ft * requirements.plot_length_ft
        requirements.missing_critical_info = [
            field for field in normalize_missing_fields(requirements.missing_critical_info)
            if field != "plot_area_sqft"
        ]
    return requirements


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
    if plot_area is not None and width is not None and length is not None:
        calculated_area = width * length
        if not isclose(plot_area, calculated_area, rel_tol=0, abs_tol=0.01):
            errors.append(
                f"Plot area mismatch: {plot_area:g} sq ft does not equal "
                f"width × length ({width:g} × {length:g} = {calculated_area:g} sq ft)."
            )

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
