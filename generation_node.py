"""LangGraph node: confirmed requirements -> floor plan."""
import os, uuid
from langchain_core.messages import AIMessage
from pipeline import DEFAULT_MODEL_PATH, generate_plan

def generate_floor_plan(state) -> dict:
    out_dir = os.path.join("outputs", uuid.uuid4().hex[:8])     # one folder per generation
    try:
        result = generate_plan(state["requirements"], out_dir=out_dir,
                               model_path=os.getenv("FLOORPLAN_MODEL", DEFAULT_MODEL_PATH))
    except Exception as error:
        return {"messages": [AIMessage(content=f"Floor plan generation failed: {error}")]}
    lines = [f"Your floor plan is ready: {result['image']}"]
    if result["problems"]:
        lines.append("Draft only, needs review: " + "; ".join(result["problems"]))
    if result["not_met"]:
        lines.append("Not met: " + "; ".join(result["not_met"]))
    if result["ignored"]:
        lines.append("Not supported yet: " + "; ".join(result["ignored"]))
    lines.append("Tell me what to change, or keep this plan.")
    return {"messages": [AIMessage(content="\n".join(lines))], "plan_result": result}
