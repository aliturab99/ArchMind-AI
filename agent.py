import os
import re
import time
from typing import Annotated, Optional
from typing_extensions import TypedDict

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from shapely.geometry import Polygon

from postprocess import (
    add_default_rooms,
    apply_default_sizes,
    clarification_questions,
    default_room_summary_lines,
    is_valid_plot_outline,
    normalize_missing_fields,
    parse_ordered_plot_side_lengths,
    parse_rectangular_plot_dimensions,
    parse_trapezoid_dimensions,
    plot_outline_points,
    reconcile_plot_area,
    validate_requirements,
)
from schemas.requirementsSchema import FloorPlanRequirements, TrapezoidPlotDimensions

from generation_node import generate_floor_plan

load_dotenv()


# Store requirements as a JSON-safe dict to avoid MemorySaver msgpack warnings
class ArchMindState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    requirements: Optional[dict]
    plan_result: Optional[dict]
    user_confirmed: bool
    is_ready_for_cv: bool
    last_added: list[str]
    summary_shown: bool
    has_shown_summary: bool
    validation_errors: list[str]
    llm_error: Optional[str]
    confirmation_summary: Optional[str]


model_name = os.getenv("MODEL_NAME", "google_genai:gemini-2.5-flash")
llm = init_chat_model(model=model_name, temperature=0)
structured_llm = llm.with_structured_output(FloorPlanRequirements)

EXTRACT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a senior architectural requirements analyst for ArchMind-AI.
Extract or update floor plan requirements into the target schema.

Rules:
- Merge the user's latest message into `current_json`, keeping all prior valid details unless explicitly changed.
- When the user revises a room count or specification, replace the previous entry for that room type rather than duplicating it.
- Do NOT add separate `bathroom` entries in `rooms` for attached baths already represented by `attached_bath=True` on bedrooms—only add standalone bathrooms (e.g., powder room, common bath).
- Put missing critical information in `missing_critical_info` using field keys only: plot_dimensions, plot_area_sqft, entrance_facing, rooms, architectural_style, budget_tier, or additional_details.
- Accept plot information in any wording or unit, including dimensions supplied in a later chat turn. Convert measurements to feet and use all prior user messages; do not ask the user to repeat known plot data. Set `plot_shape` to `rectangle` only for an actual rectangle or `irregular` for any other boundary, and preserve any topology description in `plot_shape_description`. Never replace an irregular outline with its bounding rectangle.
- For any orthogonal/rectilinear plot—not just named L-, T-, or U-shapes—when the user gives perimeter side lengths in order, put every length in `plot_side_lengths_ft` and one matching direction per edge in `plot_edge_directions`. Directions are local to the front edge: `front` is +x, `inward` is +y, `back` is -x, and `outward` is -y. The first edge is `front`; directions and lengths must describe the complete closed boundary. Use this generic representation to derive corners; do not rely on a shape-specific template. For the supplied U-shaped sequence `50x40x15x25x20x25x15x40 ft`, the corresponding local directions are `front, inward, back, outward, back, inward, back, outward`.
- A compact `x`-separated list may describe component widths/depths/offsets, not one length per boundary edge. Interpret it using the stated plot shape and verify closure before treating it as a perimeter. Example: a T-shaped plot described as `50x20x15x25x15x20 ft` can mean a 50-ft-wide, 20-ft-deep front bar; 15-ft side offsets; and a 20-ft-wide, 25-ft-deep centered stem. Since 15+20+15=50, derive its full eight-edge outline: `(0,0),(50,0),(50,20),(35,20),(35,45),(15,45),(15,20),(0,20)`. Its perimeter lengths are `[50,20,15,25,20,25,15,20]`, with directions `[front,inward,back,inward,back,outward,back,outward]`. Do not ask for dimensions again when this or another stated component layout closes consistently.
- For non-orthogonal plots, convert stated corner coordinates, bearings, or offsets into ordered `plot_outline_ft` corners. Side lengths alone do not uniquely determine a general polygon; if turn directions/angles are absent and the outline is ambiguous, ask only for the missing turns/offsets rather than asking for width, depth, or area again. When a complete ordered perimeter is available, do not leave `plot_dimensions` missing; derive plot area from the polygon.
- Normalize the front-left corner to (0,0), x along the front edge, and y inward; the first two points must be the front/street edge. A rectangle uses (0,0), (width,0), (width,depth), (0,depth). For a trapezoid described by front/rear widths and left/right side lengths, preserve those values in `plot_trapezoid_ft`; Python derives its height and corners when geometrically consistent.
- If the user identifies a road or street on a compass side and gives no different entrance direction, use that side for `entrance_facing` and as the plot's front edge.
- Do not create constraints for attached baths, open kitchens, laundry, or living-room placement; Python adds these using room IDs.
- For a rectangular plot, width × length determines plot area. When `plot_outline_ft` describes an irregular plot, its polygon area is authoritative over its bounding width × depth. An irregular plot without enough information for its corners is missing `plot_dimensions`; never assume it is rectangular. Do not mark plot area as missing when it can be computed from the geometry, or mark `additional_details` missing solely because the plot is irregular. Keep a separately stated covered area unchanged.
- Check for other math/unit conflicts (for example, marla conversions) and add unresolved discrepancies to `missing_critical_info`.
- Remove items from `missing_critical_info` once resolved by the user."""),
    ("human", """Current JSON state:
{current_json}

Latest user message:
{latest_message}"""),
])
extractor = EXTRACT_PROMPT | structured_llm

# ========== Nodes ===========
def _is_retryable_error(error: Exception) -> bool:
    sources = (error, getattr(error, "response", None))
    for source in sources:
        if source is None:
            continue
        for attribute in ("status_code", "code", "status"):
            value = getattr(source, attribute, None)
            if callable(value):
                value = value()
            try:
                if int(value) in {429, 503}:
                    return True
            except (TypeError, ValueError):
                continue
    return False


def _added_rooms(previous: Optional[dict], updated: FloorPlanRequirements) -> list[str]:
    if not previous:
        return []

    prior = FloorPlanRequirements.model_validate(previous)
    old_counts: dict[tuple[str, Optional[int], bool, Optional[str]], int] = {}
    for room in prior.rooms:
        key = (room.room_type.value, room.floor, room.is_master, room.attached_to)
        old_counts[key] = old_counts.get(key, 0) + room.count

    new_counts: dict[tuple[str, Optional[int], bool, Optional[str]], int] = {}
    for room in updated.rooms:
        key = (room.room_type.value, room.floor, room.is_master, room.attached_to)
        new_counts[key] = new_counts.get(key, 0) + room.count

    additions = []
    for key, new_count in new_counts.items():
        previous_count = old_counts.get(key, 0)
        if new_count > previous_count:
            amount = new_count - previous_count
            additions.append(f"{amount}x {key[0]}")
    return additions


def extract_or_refine(state: ArchMindState) -> dict:
    latest_msg = str(state["messages"][-1].content)
    current_req_dict = state.get("requirements")
    current_json = (
        FloorPlanRequirements.model_validate(current_req_dict).model_dump_json(indent=2)
        if current_req_dict
        else "None (First turn)"
    )

    for attempt in range(3):
        try:
            updated_req: FloorPlanRequirements = extractor.invoke({
                "current_json": current_json,
                "latest_message": latest_msg,
            })
            break
        except Exception as error:
            if not _is_retryable_error(error):
                raise
            if attempt == 2:
                return {
                    "llm_error": (
                        "Gemini is temporarily busy. Please try your message again in a moment."
                    ),
                    "user_confirmed": False,
                }
            time.sleep(2 ** attempt)

    user_messages = [
        str(message.content)
        for message in state["messages"]
        if isinstance(message, HumanMessage)
    ]
    mentioned_shape = None
    shape_description = None
    for message in user_messages:
        if re.search(r"\btrapezoid(?:al)?\b", message, re.IGNORECASE):
            mentioned_shape = "trapezoid"
            shape_description = "trapezoid"
        elif re.search(r"\bU(?:-|\s)?shaped?\b", message, re.IGNORECASE):
            mentioned_shape = "u_shape"
            shape_description = "U-shaped"
        elif re.search(r"\bL(?:-|\s)?shaped?\b", message, re.IGNORECASE):
            mentioned_shape = "l_shape"
            shape_description = "L-shaped"
        elif re.search(r"\brectang(?:le|ular)\b", message, re.IGNORECASE):
            mentioned_shape = "rectangle"
            shape_description = "rectangle"
        else:
            shape_match = re.search(r"\b([a-z]+(?:-|\s)shaped?)\b", message, re.IGNORECASE)
            if shape_match:
                mentioned_shape = "other_shape"
                shape_description = shape_match.group(1)

    geometry_recovered_from_text = False
    if mentioned_shape in {"trapezoid", "l_shape", "u_shape"}:
        updated_req.plot_shape = "irregular"
        updated_req.plot_shape_description = {
            "trapezoid": "trapezoid",
            "l_shape": "L-shaped",
            "u_shape": "U-shaped",
        }[mentioned_shape]
        if mentioned_shape == "trapezoid":
            updated_req.plot_side_lengths_ft = None
            for message in reversed(user_messages):
                dimensions = parse_trapezoid_dimensions(message)
                if dimensions:
                    updated_req.plot_trapezoid_ft = TrapezoidPlotDimensions.model_validate(
                        dimensions
                    )
                    updated_req.plot_outline_ft = None
                    geometry_recovered_from_text = True
                    break
        else:
            updated_req.plot_trapezoid_ft = None
            for message in reversed(user_messages):
                side_lengths = parse_ordered_plot_side_lengths(message)
                if side_lengths:
                    updated_req.plot_side_lengths_ft = side_lengths
                    updated_req.plot_outline_ft = None
                    geometry_recovered_from_text = True
                    break
    elif mentioned_shape == "rectangle":
        updated_req.plot_shape = "rectangle"
    else:
        if mentioned_shape == "other_shape":
            updated_req.plot_shape = "irregular"
            updated_req.plot_shape_description = (
                updated_req.plot_shape_description or shape_description
            )

        outline_points = plot_outline_points(updated_req)
        has_nonrectangular_outline = False
        if outline_points and is_valid_plot_outline(outline_points):
            polygon = Polygon(outline_points)
            min_x, min_y, max_x, max_y = polygon.bounds
            has_nonrectangular_outline = (
                polygon.area < (max_x - min_x) * (max_y - min_y) - 1e-6
            )
        has_complete_edge_directions = (
            bool(updated_req.plot_side_lengths_ft)
            and updated_req.plot_edge_directions is not None
            and len(updated_req.plot_side_lengths_ft) == len(updated_req.plot_edge_directions)
        )
        if has_complete_edge_directions:
            updated_req.plot_shape = "irregular"
            updated_req.plot_outline_ft = None
        elif not has_nonrectangular_outline:
            for message in reversed(user_messages):
                side_lengths = parse_ordered_plot_side_lengths(message)
                if side_lengths and (
                    updated_req.plot_shape == "irregular"
                    or mentioned_shape == "other_shape"
                    or len(side_lengths) > 4
                ):
                    updated_req.plot_shape = "irregular"
                    updated_req.plot_shape_description = (
                        updated_req.plot_shape_description or shape_description
                    )
                    updated_req.plot_trapezoid_ft = None
                    updated_req.plot_side_lengths_ft = side_lengths
                    updated_req.plot_outline_ft = None
                    geometry_recovered_from_text = True
                    break

    can_recover_rectangle = mentioned_shape == "rectangle" or (
        mentioned_shape is None
        and updated_req.plot_shape in (None, "rectangle")
    )
    if can_recover_rectangle and not any(
        re.search(r"\b(?:irregular|non[- ]?rectangular)\b", message, re.IGNORECASE)
        for message in user_messages
    ):
        for message in reversed(user_messages):
            dimensions = parse_rectangular_plot_dimensions(message)
            if dimensions:
                updated_req.plot_shape = "rectangle"
                updated_req.plot_width_ft, updated_req.plot_length_ft = dimensions
                updated_req.plot_outline_ft = None
                updated_req.plot_side_lengths_ft = None
                updated_req.plot_edge_directions = None
                updated_req.plot_trapezoid_ft = None
                geometry_recovered_from_text = True
                break

    # Deterministic checks so critical fields are never skipped
    reconcile_plot_area(updated_req)
    missing = normalize_missing_fields(updated_req.missing_critical_info)
    if geometry_recovered_from_text and is_valid_plot_outline(
        plot_outline_points(updated_req)
    ):
        missing = [field for field in missing if field != "additional_details"]

    def ensure_missing(label: str, condition: bool):
        if condition and label not in missing:
            missing.append(label)

    outline_points = plot_outline_points(updated_req)
    ensure_missing(
        "plot_dimensions",
        not is_valid_plot_outline(outline_points),
    )
    ensure_missing("entrance_facing", not updated_req.entrance_facing)
    ensure_missing("rooms", not updated_req.rooms)
    ensure_missing("architectural_style", not updated_req.architectural_style)
    ensure_missing("budget_tier", not updated_req.budget_tier)

    updated_req.missing_critical_info = missing
    added = _added_rooms(current_req_dict, updated_req)
    add_default_rooms(updated_req)
    validation_errors = validate_requirements(updated_req)

    return {
        "requirements": updated_req.model_dump(mode="json"),
        "user_confirmed": False,
        "is_ready_for_cv": False,
        "last_added": added,
        "summary_shown": False if current_req_dict else state.get("summary_shown", False),
        "validation_errors": validation_errors,
        "llm_error": None,
        "confirmation_summary": None,
    }


def ask_clarification(state: ArchMindState) -> dict:
    missing = state["requirements"]["missing_critical_info"]
    questions = clarification_questions(missing)
    clean_text = "Please clarify the following:\n" + "\n".join(
        f"{index}. {question}" for index, question in enumerate(questions, start=1)
    )

    user_reply = interrupt({
        "type": "clarification",
        "question": clean_text,
        "missing_fields": questions,
    })

    return {
        "messages": [
            AIMessage(content=clean_text),
            HumanMessage(content=user_reply),
        ]
    }


def request_validation_changes(state: ArchMindState) -> dict:
    errors = state["validation_errors"]
    question = "\n".join(errors) + "\n\nWhat would you like to remove or reduce?"
    user_reply = interrupt({
        "type": "validation_error",
        "question": question,
        "errors": errors,
    })
    return {
        "messages": [
            AIMessage(content=question),
            HumanMessage(content=user_reply),
        ],
    }


def report_llm_error(state: ArchMindState) -> dict:
    message = state["llm_error"]
    user_reply = interrupt({"type": "error", "question": message})
    return {
        "messages": [AIMessage(content=message), HumanMessage(content=user_reply)],
        "llm_error": None,
    }


def _summary_text(req: FloorPlanRequirements) -> str:
    room_lines = [
        f"- [{room.id}] {room.count}x {room.room_type.value}"
        + (f" (Floor {room.floor})" if room.floor is not None else "")
        + (" [Master]" if room.is_master else "")
        + (" + attached bath" if room.attached_bath else "")
        + (f" (attached to {room.attached_to})" if room.attached_to else "")
        + (f" ({room.notes})" if room.notes else "")
        for room in req.rooms
    ]
    facing = req.entrance_facing.value if req.entrance_facing else "unspecified"
    plot_summary = (
        f"- Plot: trapezoid, front width {req.plot_trapezoid_ft.front_width_ft:g} ft, "
        f"rear width {req.plot_trapezoid_ft.rear_width_ft:g} ft, "
        f"depth {req.plot_length_ft:g} ft ({req.plot_area_sqft:g} sq ft)"
        if req.plot_trapezoid_ft
        else f"- Plot: {req.plot_width_ft}x{req.plot_length_ft} ft "
        f"({req.plot_area_sqft} sq ft)"
    )
    if req.plot_shape_description and not req.plot_trapezoid_ft:
        plot_summary += f", {req.plot_shape_description}"
    summary = (
        f"Here is your complete floor plan summary:\n"
        f"{plot_summary}, {req.floors} floors, facing {facing}\n"
        f"- Style & Budget: {req.architectural_style}, {req.budget_tier}\n"
        f"- Kitchen: {req.kitchen_style.value if req.kitchen_style else 'standard'}\n"
        f"- Rooms:\n" + "\n".join(room_lines)
    )
    if req.plot_outline_ft:
        corners = ", ".join(
            f"({point.x_ft:g}, {point.y_ft:g})" for point in req.plot_outline_ft
        )
        summary += f"\n- Plot corners in feet (front edge first): {corners}"
    if req.plot_trapezoid_ft:
        dimensions = req.plot_trapezoid_ft
        summary += (
            f"\n- Trapezoid side lengths in feet: left {dimensions.left_side_ft:g}, "
            f"right {dimensions.right_side_ft:g}"
        )
    default_lines = default_room_summary_lines(req)
    if default_lines:
        summary += "\n- " + "\n- ".join(default_lines)
    if req.assumptions:
        summary += "\n- Assumptions: " + ", ".join(req.assumptions)
    return summary + "\n\nReply 'confirm' to generate your floor plan, or tell me what to change."


def confirm_requirements(state: ArchMindState) -> dict:
    """Allows the user to review, request edits, or confirm before CV generation."""
    req = FloorPlanRequirements.model_validate(state["requirements"])
    summary_text = _summary_text(req)
    last_added = state.get("last_added", [])
    has_shown_summary = state.get("has_shown_summary", False)
    if has_shown_summary and not state.get("summary_shown") and last_added:
        question = f"Added: {', '.join(last_added)}\nType 'show summary' to review the updated plan, or 'confirm' to generate it."
    elif has_shown_summary and not state.get("summary_shown"):
        question = "Your requirements are updated. Type 'show summary' to review the plan, or 'confirm' to generate it."
    else:
        question = summary_text

    user_reply = interrupt({
        "type": "confirmation",
        "question": question,
    })
    response_messages = [AIMessage(content=question), HumanMessage(content=user_reply)]
    normalized_reply = user_reply.strip().lower()

    if normalized_reply in {"show summary", "summary"}:
        user_reply = interrupt({"type": "confirmation", "question": summary_text})
        response_messages.extend([
            AIMessage(content=summary_text),
            HumanMessage(content=user_reply),
        ])
        normalized_reply = user_reply.strip().lower()
        summary_shown = True
    elif normalized_reply in {"confirm", "yes", "ok", "looks good", "finalize", "done", "generate"}:
        return {
            "messages": response_messages,
            "user_confirmed": True,
            "summary_shown": True,
            "has_shown_summary": True,
            "last_added": [],
            "confirmation_summary": summary_text if question != summary_text else None,
        }

    is_confirmed = normalized_reply in {"confirm", "yes", "ok", "looks good", "finalize", "done", "generate"}
    summary_shown = state.get("summary_shown", False) or question == summary_text or normalized_reply in {"show summary", "summary"}

    return {
        "messages": response_messages,
        "user_confirmed": is_confirmed,
        "summary_shown": summary_shown,
        "has_shown_summary": has_shown_summary or summary_shown,
        "last_added": [],
        "confirmation_summary": None,
    }


def prepare_cv_payload(state: ArchMindState) -> dict:
    req = FloorPlanRequirements.model_validate(state["requirements"])
    apply_default_sizes(req)
    return {
        "messages": [AIMessage(content="Confirmed! Starting floor plan generation...")],
        "requirements": req.model_dump(mode="json"),
        "is_ready_for_cv": True,
    }


# ========== Routing ==========
def route_after_extraction(state: ArchMindState) -> str:
    if state.get("llm_error"):
        return "report_llm_error"
    if len(state["requirements"]["missing_critical_info"]) > 0:
        return "ask_clarification"
    if state.get("validation_errors"):
        return "request_validation_changes"
    return "confirm_requirements"


def route_after_confirmation(state: ArchMindState) -> str:
    if state.get("user_confirmed"):
        return "prepare_cv_payload"
    # If the user typed changes instead of "confirm", route back into extraction!
    return "extract_or_refine"


# ========== Build Graph ==========
builder = StateGraph(ArchMindState)
builder.add_node("extract_or_refine", extract_or_refine)
builder.add_node("ask_clarification", ask_clarification)
builder.add_node("request_validation_changes", request_validation_changes)
builder.add_node("report_llm_error", report_llm_error)
builder.add_node("confirm_requirements", confirm_requirements)
builder.add_node("prepare_cv_payload", prepare_cv_payload)

builder.add_edge(START, "extract_or_refine")
builder.add_conditional_edges(
    "extract_or_refine",
    route_after_extraction,
    {
        "report_llm_error": "report_llm_error",
        "ask_clarification": "ask_clarification",
        "request_validation_changes": "request_validation_changes",
        "confirm_requirements": "confirm_requirements",
    },
)
builder.add_edge("ask_clarification", "extract_or_refine")
builder.add_edge("request_validation_changes", "extract_or_refine")
builder.add_edge("report_llm_error", "extract_or_refine")
builder.add_conditional_edges(
    "confirm_requirements",
    route_after_confirmation,
    {
        "prepare_cv_payload": "prepare_cv_payload",
        "extract_or_refine": "extract_or_refine",
    },
)
builder.add_node("generate_floor_plan", generate_floor_plan)
builder.add_edge("prepare_cv_payload", "generate_floor_plan")
builder.add_edge("generate_floor_plan", END)

archmind_agent = builder.compile(checkpointer=MemorySaver())