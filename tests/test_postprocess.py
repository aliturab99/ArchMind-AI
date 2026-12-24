from copy import deepcopy

from schemas.requirementsSchema import (
    Direction,
    FloorPlanRequirements,
    RoomRequirement,
    RoomType,
)
from postprocess import (
    add_default_rooms,
    apply_default_sizes,
    clarification_questions,
    default_room_summary_lines,
    validate_requirements,
)


# The previous run's described 900-sq-ft plan, represented as its preprocessed JSON input.
LAST_RUN_JSON = {
    "plot_area_sqft": 900,
    "plot_width_ft": 30,
    "plot_length_ft": 30,
    "floors": 1,
    "entrance_facing": "north",
    "architectural_style": "modern",
    "budget_tier": "standard",
    "kitchen_style": "open",
    "rooms": [
        {
            "room_type": "bedroom",
            "count": 1,
            "floor": 1,
            "is_master": True,
            "attached_bath": True,
            "min_area_sqft": None,
        },
        {
            "room_type": "bedroom",
            "count": 1,
            "floor": 1,
            "is_master": False,
            "attached_bath": False,
            "min_area_sqft": None,
        },
        {"room_type": "kitchen", "floor": 1},
        {"room_type": "laundry", "floor": 1},
        {"room_type": "staircase", "floor": None},
    ],
    "defaults_added": [],
}


def last_run_requirements() -> FloorPlanRequirements:
    return FloorPlanRequirements.model_validate(deepcopy(LAST_RUN_JSON))


def test_defaults_list_and_summary_only_include_unrequested_default_rooms():
    requirements = last_run_requirements()
    requirements.rooms.append(
        RoomRequirement(room_type=RoomType.BEDROOM, floor=1)
    )
    requirements.rooms.append(
        RoomRequirement(room_type=RoomType.BATH, notes="common bath")
    )

    add_default_rooms(requirements)

    assert requirements.defaults_added == ["living"]
    assert all(not value.startswith("attached bath") for value in requirements.defaults_added)
    summary_lines = default_room_summary_lines(requirements)
    assert summary_lines == ["A living room was added by default; you can remove it."]


def test_assigns_floor_one_when_a_room_floor_is_null_on_single_floor_plan():
    requirements = last_run_requirements()

    add_default_rooms(requirements)

    assert all(room.floor == 1 for room in requirements.rooms)


def test_clarification_questions_are_plain_english_and_deduplicated():
    questions = clarification_questions([
        "plot_dimensions",
        "plot_dimensions",
        "Plot width and length (e.g., 40x60 ft)",
        "entrance_facing",
        "unrecognized_schema_field",
    ])

    assert questions == [
        "What are the plot width and length in feet?",
        "Which direction does the main entrance face: north, south, east, or west?",
        "Could you clarify the incomplete or conflicting details in your request?",
    ]
    assert all("plot_dimensions" not in question for question in questions)
    assert all("entrance_facing" not in question for question in questions)


def test_expands_counts_and_links_attached_bath_to_unique_bedroom_id():
    requirements = last_run_requirements()
    requirements.rooms[1].count = 2

    add_default_rooms(requirements)

    ids = [room.id for room in requirements.rooms]
    bedrooms = [room for room in requirements.rooms if room.room_type == RoomType.BEDROOM]
    attached_baths = [
        room for room in requirements.rooms
        if room.room_type == RoomType.BATH and room.attached_to
    ]
    master = next(room for room in bedrooms if room.is_master)

    assert len(bedrooms) == 3
    assert all(room.count == 1 for room in requirements.rooms)
    assert len(ids) == len(set(ids))
    assert all(ids)
    assert master.id == "bed_master"
    assert {room.attached_to for room in attached_baths} == {master.id}
    assert len(attached_baths) == 1


def test_generates_id_based_room_constraints():
    requirements = add_default_rooms(last_run_requirements())
    generated = {
        (constraint.room_a, constraint.relation, constraint.room_b)
        for constraint in requirements.constraints
    }

    assert ("bath_master", "adjacent_to", "bed_master") in generated
    assert ("kitchen", "open_to", "living") in generated
    assert ("laundry", "adjacent_to", "kitchen") in generated
    assert any(
        constraint.room_a == "living"
        and constraint.relation == "located_at"
        and constraint.target_direction == Direction.NORTH
        for constraint in requirements.constraints
    )
    ids = {room.id for room in requirements.rooms}
    assert all(
        constraint.room_a in ids and (constraint.room_b is None or constraint.room_b in ids)
        for constraint in requirements.constraints
    )


def test_defaults_covered_area_and_records_assumption_separately():
    requirements = last_run_requirements()

    add_default_rooms(requirements)

    assert requirements.covered_area_per_floor_sqft == 900
    assert requirements.assumptions == ["no setbacks assumed"]
    assert "no setbacks assumed" not in requirements.defaults_added
    assert all(room_id in {room.id for room in requirements.rooms} for room_id in requirements.defaults_added)


def test_rejects_room_area_that_is_too_large_for_plot():
    data = deepcopy(LAST_RUN_JSON)
    data["plot_area_sqft"] = 200
    requirements = add_default_rooms(FloorPlanRequirements.model_validate(data))

    errors = validate_requirements(requirements)

    assert any("plot too small" in error.lower() for error in errors)


def test_rejects_invalid_entrance_facing():
    errors = validate_requirements({
        "entrance_facing": "up",
        "rooms": [],
    })

    assert any("north, south, east, or west" in error for error in errors)


def test_does_not_add_a_second_living_room():
    requirements = last_run_requirements()
    requirements.rooms.append(RoomRequirement(room_type=RoomType.LIVING))

    add_default_rooms(requirements)

    assert sum(
        room.room_type in {RoomType.LIVING, RoomType.LIVING_ROOM}
        for room in requirements.rooms
    ) == 1


def test_fills_default_sizes_only_when_applied():
    requirements = add_default_rooms(last_run_requirements())
    master_bedroom = next(
        room for room in requirements.rooms
        if room.room_type == RoomType.BEDROOM and room.is_master
    )
    assert master_bedroom.min_area_sqft is None

    apply_default_sizes(requirements)

    assert master_bedroom.min_area_sqft == 150
