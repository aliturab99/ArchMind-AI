import os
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

from postprocess import (
    add_default_rooms,
    apply_default_sizes,
    clarification_questions,
    default_room_summary_lines,
    normalize_missing_fields,
    reconcile_plot_area,
    validate_requirements,
)
from schemas.requirementsSchema import FloorPlanRequirements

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
- Do not create constraints for attached baths, open kitchens, laundry, or living-room placement; Python adds these using room IDs.
- When both plot width and length in feet are provided, set plot area to width × length; that calculation is authoritative over a conflicting stated plot area. Do not flag this resolved mismatch as missing information. Keep a separately stated covered area unchanged.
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

    # Deterministic checks so critical fields are never skipped
    reconcile_plot_area(updated_req)
    missing = normalize_missing_fields(updated_req.missing_critical_info)

    def ensure_missing(label: str, condition: bool):
        if condition and label not in missing:
            missing.append(label)

    ensure_missing("plot_dimensions", not updated_req.plot_width_ft or not updated_req.plot_length_ft)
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
    summary = (
        f"Here is your complete floor plan summary:\n"
        f"- Plot: {req.plot_width_ft}x{req.plot_length_ft} ft "
        f"({req.plot_area_sqft} sq ft), {req.floors} floors, facing {facing}\n"
        f"- Style & Budget: {req.architectural_style}, {req.budget_tier}\n"
        f"- Kitchen: {req.kitchen_style.value if req.kitchen_style else 'standard'}\n"
        f"- Rooms:\n" + "\n".join(room_lines)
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