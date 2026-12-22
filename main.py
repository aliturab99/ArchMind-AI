from langchain_core.messages import HumanMessage
from langgraph.types import Command

from healpers.requirementsGethering import extract_requirements

from agent import archmind_agent
from schemas.requirementsSchema import FloorPlanRequirements

# user_text = (
#     "Assalam o Alaikum, I want to build a modern contemporary double-story house on a "
#     "40x60 north-facing plot. On the ground floor, I need 1 master bedroom (at least 14x16 ft) "
#     "with an attached bath and walk-in closet, a spacious drawing/dining room, a TV lounge, "
#     "an open American-style kitchen plus a small dirty kitchen at the back, a powder room, "
#     "and a car porch big enough for two cars. Upstairs should have 2 regular bedrooms with "
#     "attached baths, a small study corner, and a front terrace. Keep the budget economical to "
#     "mid-range, and make sure we leave a 5-foot setback at the rear for ventilation and laundry."
# )

# user_text = (
#     "Looking for a 5 marla double story house plan, plot size is roughly 40x60 facing north. "
#     "Need 3 bedrooms total with attached baths, an open kitchen, and a lounge. We want good "
#     "natural sunlight in the bedrooms and a small front lawn. Not sure yet whether the stairs "
#     "should go up from inside the lounge or from the car porch for rental separation, and we "
#     "haven't finalized the budget tier or exterior style yet."
# )

# user_text = (
#     "Design a 2-floor minimalist house on a 40 by 60 ft north-facing corner plot. We need 3 "
#     "ensuite bedrooms—minimum 180 sq ft each—an open kitchen connected to the dining area, "
#     "and a servant quarter with a separate entrance. Do NOT include a basement, swimming pool, "
#     "or bathtubs (showers only). Avoid placing any bedroom on the south-west corner due to "
#     "heat, and keep the main entrance strictly on the north side."
# )

# user_text = (
#     "hey so we bought a 5 marla plot (north face) — actually wait the covered area per floor "
#     "shouldn't cross 1125 sqft cuz of society bylaws. 2 stories. need 3 beds all attached "
#     "washrooms, make one of them a proper master bed maybe 15 by 18. open kitchen downstairs "
#     "no closed partition!! oh and definitely need space for stairs inside, a small store room "
#     "under the stairs, and parking for 1 SUV + 2 bikes. luxury finish if possible."
# )

# requirements = extract_requirements(user_text)

# print("All Requirements:", requirements)

# if requirements.missing_critical_info:
#     print("Need more details:", requirements.missing_critical_info)
# else:
#     print("Ready for CV generation with:", requirements.model_dump())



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