"""ArchMind-AI web app.   pip install streamlit    then:   streamlit run app.py"""
import hashlib, importlib, json, os, sys, uuid
from pathlib import Path
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
st.set_page_config(page_title="ArchMind-AI", page_icon="🏠", layout="wide")

AGENT_DEPENDENCIES = (
    "schemas.requirementsSchema",
    "postprocess",
    "clean",
    "floorplan",
    "quality",
    "planner",
    "pipeline",
    "generation_node",
)


def find_agent_file():
    for file in sorted(ROOT.glob("*.py")):
        if file.name != "app.py" and "\narchmind_agent = " in file.read_text(
            encoding="utf-8",
            errors="ignore",
        ):
            return file
    raise RuntimeError("No file with 'archmind_agent = ...' found next to app.py")


def agent_source_signature(agent_file):
    digest = hashlib.sha256()
    for module_name in (*AGENT_DEPENDENCIES, agent_file.stem):
        source = ROOT.joinpath(*module_name.split(".")).with_suffix(".py")
        if source.is_file():
            digest.update(module_name.encode("utf-8"))
            digest.update(source.read_bytes())
    return digest.hexdigest()


@st.cache_resource(max_entries=1)
def load_agent(module_name, source_signature):
    if not source_signature:
        raise ValueError("An agent source signature is required.")
    for dependency in (*AGENT_DEPENDENCIES, module_name):
        module = sys.modules.get(dependency)
        if module is not None:
            importlib.reload(module)
    return importlib.import_module(module_name).archmind_agent

agent_file = find_agent_file()
source_signature = agent_source_signature(agent_file)
agent = load_agent(agent_file.stem, source_signature)
ss = st.session_state

def reset():
    ss.thread, ss.chat, ss.waiting, ss.plan = uuid.uuid4().hex, [], False, None
    ss.kind = None

if "kind" not in ss:
    reset()
elif ss.get("agent_source_signature") != source_signature:
    reset()
    ss.chat.append((
        "assistant",
        "The floor-plan engine was refreshed. Start a new project to use the updated requirements.",
    ))
ss.agent_source_signature = source_signature
config = {"configurable": {"thread_id": ss.thread}}

def send(text):
    ss.chat.append(("user", text))
    payload = Command(resume=text) if ss.waiting else {"messages": [HumanMessage(content=text)]}
    try:
        result = agent.invoke(payload, config)
    except Exception as error:
        ss.chat.append(("assistant", f"Something went wrong: {error}\n\nPress **New project** and try again."))
        return
    pause = result.get("__interrupt__")
    ss.waiting = bool(pause)
    ss.kind = pause[0].value.get("type") if pause else None
    if pause:                                   # the agent is asking a question
        ss.chat.append(("assistant", pause[0].value["question"]))
        return
    last = result["messages"][-1]
    if isinstance(last, AIMessage): ss.chat.append(("assistant", last.content))
    if result.get("plan_result"): ss.plan = result["plan_result"]

def another_layout():
    from pipeline import generate_plan
    requirements = agent.get_state(config).values["requirements"]
    try:
        ss.plan = generate_plan(requirements, out_dir=os.path.join("outputs", uuid.uuid4().hex[:8]),
                                model_path=os.getenv("FLOORPLAN_MODEL", "/floorplan/best.pt"))
    except Exception as error:
        st.error(f"Generation failed: {error}")

def provider_api_key(provider):
    names = ("OPENAI_API_KEY",) if provider == "openai" else ("GEMINI_API_KEY", "GOOGLE_API_KEY")
    return next((os.getenv(name) for name in names if os.getenv(name)), None)


# ---------- look: an architect's drawing sheet ----------
st.html("""<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@112,600;112,800&family=Source+Sans+3:wght@400;600&display=swap');
html, body, .stApp, p, li, button, textarea {font-family:'Source Sans 3',sans-serif}
h1,h2,h3 {font-family:'Archivo',sans-serif !important; font-stretch:112%; letter-spacing:-.01em}
header[data-testid="stHeader"] {background:transparent}
.block-container {max-width:1320px; padding-top:3rem}
.sheet {background-color:#123A63; color:#fff; padding:26px 30px; border-radius:6px;
  background-image:linear-gradient(#ffffff17 1px,transparent 1px),linear-gradient(90deg,#ffffff17 1px,transparent 1px);
  background-size:24px 24px; display:flex; flex-wrap:wrap; gap:18px; justify-content:space-between; align-items:flex-end}
.sheet h1 {color:#fff; margin:0; padding:0; font-size:2.3rem}
.sheet p {margin:6px 0 0; color:#CFE0F1; font-size:1.05rem}
.steps {display:flex; gap:6px; list-style:none; margin:0; padding:0}
.steps li {padding:7px 14px; border:1px solid #ffffff55; border-radius:4px; color:#CFE0F1}
.steps li.on {background:#fff; color:#123A63; border-color:#fff; font-weight:600}
[data-testid="stChatMessage"] {background:#000; color:#fff; border:1px solid #333}
.draft {border:1px dashed #9DB1C6; border-radius:6px; padding:70px 24px; text-align:center; color:#52677D}
</style>""")

def rooms_table(plan):
    d = plan.get("plan_data") or json.loads(Path(plan["plan"]).read_text())
    s, names = d["scale"], ["living", "kitchen", "bedroom", "bathroom", "balcony", "storage", "stair", "garden", "parking", "pool"]
    rows = []
    for i, (t, r) in enumerate(d["rooms"]):
        area = abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(r, r[1:] + r[:1]))) / 2 / s**2
        xs, ys = [p[0] for p in r], [p[1] for p in r]
        rows.append({"Room": d.get("names", {}).get(str(i), names[t]), "Type": names[t], "Area (sq ft)": round(area * 10.764),
                     "Size (ft)": f"{(max(xs)-min(xs))/s*3.281:.0f} × {(max(ys)-min(ys))/s*3.281:.0f}"})
    return rows

step = 3 if ss.plan and not ss.waiting else 2 if ss.kind == "confirmation" else 1
steps = "".join(f'<li class="{"on" if n == step else ""}">{n}. {t}</li>' for n, t in enumerate(["Describe", "Confirm", "Your plan"], 1))
st.html(f'<div class="sheet"><div><h1>ArchMind-AI</h1><p>Tell us about your home and get a draft floor plan.</p></div><ol class="steps">{steps}</ol></div>')

_, new_col = st.columns([5, 1])
new_col.button("New project", on_click=reset, width="stretch")
chat_col, plan_col = st.columns([1, 1.35], gap="large")
prompt = None

with chat_col:
    st.subheader("Your requirements")
    box = st.container(height=460, border=False)
    if not ss.chat:
        with box:
            st.write("Start with your plot size, the side the entrance faces and the rooms you need. Or try an example:")
            for example in ("30 x 40 ft, facing south, 2 bedrooms, open kitchen, modern, standard budget",
                            "45 x 45 ft, facing east, 3 bedrooms with one attached bath, laundry and car porch"):
                if st.button(example, width="stretch"): prompt = example
    if ss.kind == "confirmation" and st.button("Confirm and generate", type="primary", width="stretch"):
        prompt = "confirm"
    prompt = st.chat_input("Type your answer or a change") or prompt
    if prompt:
        with st.spinner("Working on it. A new plan can take a few minutes."):
            send(prompt)
        st.rerun()
    with box:
        for role, message in ss.chat:
            st.chat_message(role).markdown(str(message).replace("\n", "  \n"))

with plan_col:
    st.subheader("Floor plan")
    plan = ss.plan
    if not plan:
        st.html('<div class="draft">Your drawing will appear here after you confirm your requirements.</div>')
    else:
        if plan.get("problems"):
            st.warning("Draft only, needs review: " + "; ".join(plan["problems"]))
        if plan.get("ai_refined"):
            st.info(f"AI-refined with {plan['ai_refined'].title()}. Review the layout before construction.")
        rows = rooms_table(plan)
        for col, (label, value) in zip(st.columns(3), [("Rooms", len(rows)),
                ("Room area", f"{sum(r['Area (sq ft)'] for r in rows):,} sq ft"),
                ("Requirements met", f"{len(plan['met'])} of {len(plan['met']) + len(plan['not_met'])}")]):
            col.metric(label, value, border=True)
        from ai_refine import refine_plan
        preferred_provider = "openai" if provider_api_key("openai") else "gemini"
        provider = st.selectbox(
            "AI refinement provider",
            ("openai", "gemini"),
            index=("openai", "gemini").index(preferred_provider),
            format_func=lambda value: "OpenAI" if value == "openai" else "Gemini",
        )
        api_key = provider_api_key(provider)
        if st.button("Improve layout with AI", type="primary", disabled=not api_key):
            try:
                with st.spinner(f"Sending the plan image and data to {provider.title()}..."):
                    requirements = agent.get_state(config).values["requirements"]
                    ss.plan = refine_plan(plan, requirements, provider, api_key)
            except Exception as error:
                st.error(f"AI refinement failed: {error}")
            else:
                st.rerun()
        if not api_key:
            key_name = "OPENAI_API_KEY" if provider == "openai" else "GEMINI_API_KEY or GOOGLE_API_KEY"
            st.caption(f"Set {key_name} in your environment or .env file to enable AI refinement.")
        drawing, table, checks = st.tabs(["Drawing", "Rooms", "Requirements"])
        with drawing:
            st.image(plan.get("image_data", plan["image"]), width="stretch")
        with table:
            st.dataframe(rows, width="stretch", hide_index=True)
        with checks:
            for title, key, icon in (("Not met", "not_met", "❌"), ("Met", "met", "✅"), ("Not supported yet", "ignored", "➖")):
                if plan.get(key):
                    st.markdown(f"**{title}**\n\n" + "\n".join(f"- {icon} {item}" for item in plan[key]))
        a, b, c = st.columns(3)
        # if a.button("Try another layout", width="stretch"):
        #     with st.spinner("Generating another layout"):
        #         another_layout()
        #     st.rerun()
        if plan.get("ai_refined"):
            st.caption("AI-refined changes are only shown in this session; no refined files are saved.")
        else:
            b.download_button("Download drawing", Path(plan["image"]).read_bytes(), "floor_plan.png", "image/png", width="stretch")
            c.download_button("Download plan data", Path(plan["plan"]).read_bytes(), "floor_plan.json", "application/json", width="stretch")
