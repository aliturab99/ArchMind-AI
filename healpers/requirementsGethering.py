import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from schemas.requirementsSchema import FloorPlanRequirements

load_dotenv()

# Keep system instructions general (no f-string with user_message)
SYSTEM_PROMPT = """You are a senior architectural requirements analyst.
Extract floor plan requirements into the target schema.

Rules:
- Never guess or invent unstated specifications.
- If the user states undecided choices (e.g., "not sure whether X or Y", "haven't finalized Z"), add them to `missing_critical_info`.
- Check for math and unit conflicts (e.g., 1 marla = 225 sq ft in standard Pakistani urban plots; if "5 marla" [1,125 sq ft] is stated alongside a "40x60" plot [2,400 sq ft] without specifying whether 1,125 sq ft is the covered footprint per floor, flag the area discrepancy in `missing_critical_info`).
"""


def build_extractor():
    model_name = os.getenv("MODEL_NAME", "google_genai:gemini-2.5-flash")

    llm = init_chat_model(
        model=model_name,
        temperature=0,  # Deterministic extraction
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{user_message}"),
    ])

    structured_llm = llm.with_structured_output(FloorPlanRequirements)
    return prompt | structured_llm


def extract_requirements(user_message: str) -> FloorPlanRequirements:
    extractor = build_extractor()
    # Calling .invoke() executes the chain and returns a FloorPlanRequirements instance
    result: FloorPlanRequirements = extractor.invoke({"user_message": user_message})
    return result


# if __name__ == "__main__":
#     sample_message = (
#         "I want a 2-story house on a 25x50 plot facing north. "
#         "Need 3 bedrooms with attached baths and an open kitchen."
#     )

#     requirements = extract_requirements(sample_message)

#     # 1. Access fields directly as Python attributes
#     print("Floors:", requirements.floors)
#     print("Facing:", requirements.entrance_facing)
#     print("Rooms:", requirements.rooms)

#     # 2. Or export as a dictionary / JSON for your next pipeline step
#     print("\nValidated JSON Output:")
#     print(requirements.model_dump_json(indent=2))
