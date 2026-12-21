import os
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

from schemas.requirementsSchema import FloorPlanRequirements

load_dotenv()


# Helper to extract clean text from Gemini's content blocks
def get_message_text(msg: AIMessage) -> str:
    if isinstance(msg.content, str):
        return msg.content
    if isinstance(msg.content, list):
        return "".join(
            block.get("text", "")
            for block in msg.content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return str(msg.content)


# Store requirements as a JSON-safe dict to avoid MemorySaver msgpack warnings
class ArchMindState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    requirements: Optional[dict]
    user_confirmed: bool
    is_ready_for_cv: bool


model_name = os.getenv("MODEL_NAME", "google_genai:gemini-2.5-flash")
llm = init_chat_model(model=model_name)
structured_llm = llm.with_structured_output(FloorPlanRequirements)

EXTRACT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a senior architectural requirements analyst for ArchMind-AI.
Extract or update floor plan requirements into the target schema.

Rules:
- Merge the user's latest message into `current_json`, keeping all prior valid details unless explicitly changed.
- When the user revises a room count or specification, replace the previous entry for that room type rather than duplicating it.
- Do NOT add separate `bathroom` entries in `rooms` for attached baths already represented by `attached_bath=True` on bedrooms—only add standalone bathrooms (e.g., powder room, common bath).
- Use `room_b="entrance"` (or `plot_side="rear"`) for constraints referencing the main entrance.
- Check for math/unit conflicts (1 marla = 225 sq ft; e.g., 10 marla = 2,250 sq ft vs 40x60 = 2,400 sq ft) and add discrepancies to `missing_critical_info`.
- Remove items from `missing_critical_info` once resolved by the user."""),
    ("human", """Current JSON state:
{current_json}

Latest user message:
{latest_message}"""),
])

QUESTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful architectural assistant.
Ask the user to clarify ONLY the items listed in `missing_items`.
Keep it conversational, numbered, and brief."""),
    ("human", "Missing items to clarify:\n{missing_items}"),
])


# ========== Nodes ===========
def extract_or_refine(state: ArchMindState) -> dict:
    latest_msg = state["messages"][-1].content
    current_req_dict = state.get("requirements")
    current_json = (
        FloorPlanRequirements.model_validate(current_req_dict).model_dump_json(indent=2)
        if current_req_dict
        else "None (First turn)"
    )

    updated_req: FloorPlanRequirements = (EXTRACT_PROMPT | structured_llm).invoke({
        "current_json": current_json,
        "latest_message": latest_msg,
    })

    # Deterministic checks so critical fields are never skipped
    missing = list(updated_req.missing_critical_info)

    def ensure_missing(label: str, condition: bool):
        if condition and not any(label.lower() in m.lower() for m in missing):
            missing.append(label)

    ensure_missing("Plot width and length (e.g., 40x60 ft)", not updated_req.plot_width_ft or not updated_req.plot_length_ft)
    ensure_missing("Entrance facing direction (north, south, east, or west)", not updated_req.entrance_facing)
    ensure_missing("Required rooms list", not updated_req.rooms)
    ensure_missing("Architectural style (e.g., modern, minimalist, contemporary)", not updated_req.architectural_style)
    ensure_missing("Budget tier (economy, standard, or luxury)", not updated_req.budget_tier)

    updated_req.missing_critical_info = missing

    return {
        "requirements": updated_req.model_dump(mode="json"),
        "user_confirmed": False,
        "is_ready_for_cv": False,
    }


def ask_clarification(state: ArchMindState) -> dict:
    missing = state["requirements"]["missing_critical_info"]
    raw_msg = (QUESTION_PROMPT | llm).invoke({
        "missing_items": "\n".join(f"- {item}" for item in missing)
    })
    clean_text = get_message_text(raw_msg)

    user_reply = interrupt({
        "type": "clarification",
        "question": clean_text,
        "missing_fields": missing,
    })

    return {
        "messages": [
            AIMessage(content=clean_text),
            HumanMessage(content=user_reply),
        ]
    }


def confirm_requirements(state: ArchMindState) -> dict:
    """Allows the user to review, request edits, or confirm before CV generation."""
    req = FloorPlanRequirements.model_validate(state["requirements"])
    room_lines = [
        f"- {r.count}x {r.room_type.value}"
        + (f" (Floor {r.floor})" if r.floor else "")
        + (" [Master]" if r.is_master else "")
        + (" + attached bath" if r.attached_bath else "")
        + (f" ({r.notes})" if r.notes else "")
        for r in req.rooms
    ]

    summary_text = (
        f"Here is your complete floor plan summary:\n"
        f"- Plot: {req.plot_width_ft}x{req.plot_length_ft} ft ({req.plot_area_sqft} sq ft), {req.floors} floors, facing {req.entrance_facing.value}\n"
        f"- Style & Budget: {req.architectural_style}, {req.budget_tier}\n"
        f"- Kitchen: {req.kitchen_style.value if req.kitchen_style else 'standard'}\n"
        f"- Rooms:\n" + "\n".join(room_lines) + "\n\n"
        f"Reply **'confirm'** to generate your floor plan, or tell me anything you want to change."
    )

    user_reply = interrupt({
        "type": "confirmation",
        "question": summary_text,
    })

    is_confirmed = user_reply.strip().lower() in {"confirm", "yes", "ok", "looks good", "finalize", "done", "generate"}

    return {
        "messages": [
            AIMessage(content=summary_text),
            HumanMessage(content=user_reply),
        ],
        "user_confirmed": is_confirmed,
    }


def prepare_cv_payload(state: ArchMindState) -> dict:
    return {
        "messages": [AIMessage(content="Confirmed! Starting floor plan generation...")],
        "is_ready_for_cv": True,
    }


# ========== Routing ==========
def route_after_extraction(state: ArchMindState) -> str:
    if len(state["requirements"]["missing_critical_info"]) > 0:
        return "ask_clarification"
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
builder.add_node("confirm_requirements", confirm_requirements)
builder.add_node("prepare_cv_payload", prepare_cv_payload)

builder.add_edge(START, "extract_or_refine")
builder.add_conditional_edges(
    "extract_or_refine",
    route_after_extraction,
    {
        "ask_clarification": "ask_clarification",
        "confirm_requirements": "confirm_requirements",
    },
)
builder.add_edge("ask_clarification", "extract_or_refine")
builder.add_conditional_edges(
    "confirm_requirements",
    route_after_confirmation,
    {
        "prepare_cv_payload": "prepare_cv_payload",
        "extract_or_refine": "extract_or_refine",
    },
)
builder.add_edge("prepare_cv_payload", END)

archmind_agent = builder.compile(checkpointer=MemorySaver())