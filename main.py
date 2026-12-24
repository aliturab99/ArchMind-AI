from langchain_core.messages import HumanMessage
from langgraph.types import Command

from healpers.requirementsGethering import extract_requirements

from agent import archmind_agent
from schemas.requirementsSchema import FloorPlanRequirements

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "session_001"}}

    initial_text = input("Describe your dream house: ")
    result = archmind_agent.invoke(
        {
            "messages": [HumanMessage(content=initial_text)],
            "requirements": None,
            "user_confirmed": False,
            "is_ready_for_cv": False,
            "last_added": [],
            "summary_shown": False,
            "has_shown_summary": False,
            "validation_errors": [],
            "llm_error": None,
            "confirmation_summary": None,
        },
        config=config,
    )

    # Keep looping as long as the graph hits an interrupt() for missing details
    while "__interrupt__" in result:
        interrupt_payload = result["__interrupt__"][0].value
        print(f"\nArchMind AI:\n{interrupt_payload['question']}\n")

        follow_up = input("You: ")
        result = archmind_agent.invoke(Command(resume=follow_up), config=config)

    # Once all clarifications are resolved, extract final Pydantic object for CV
    print("\n--- READY FOR CV GENERATION ---")
    if result.get("confirmation_summary"):
        print(result["confirmation_summary"])

    # Re-hydrate into a Pydantic model if your CV pipeline expects model attributes
    final_req = FloorPlanRequirements.model_validate(result["requirements"])
    print(final_req.model_dump_json(indent=2))