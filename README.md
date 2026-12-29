# ArchMind-AI

## Streamlit app

Run the design assistant with `streamlit run app.py`. After confirming your
home requirements, the app displays the generated architectural plan and lets
you change room types, remove rooms, or use the model to redraw/add rooms. AI
redraw and add actions require a trained model at `floorplan/best.pt`; set
`FLOORPLAN_MODEL` if it is stored elsewhere.

### AI plan refinement

After generating a plan, choose **OpenAI** or **Gemini** and click
**Improve layout with AI**. The selected provider receives the plan PNG and
JSON, returns revised room geometry and room-to-room door/opening connections,
and the app validates and renders the result in memory. The refined result is
shown only for the current session; no refined files are saved, and the original
draft remains unchanged. AI refinement is optional and requires an API key in
the environment or `.env` file:

| Provider | API key | Model override |
|---|---|---|
| OpenAI | `OPENAI_API_KEY` | `OPENAI_FLOORPLAN_MODEL` (default `gpt-4.1`) |
| Gemini | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | `GEMINI_FLOORPLAN_MODEL` (default `gemini-2.5-pro`) |

Review AI-refined plans before construction.

Describe plots in any unit or format. Irregular boundaries are converted to
ordered corner coordinates in feet, preserved as the generation model's plot
outline, and checked so generated rooms remain within the boundary.
For any orthogonal irregular plot, provide every side length and its direction
in perimeter order from the front/street edge. Directions are relative to the
front edge (`front`, `inward`, `back`, `outward`), so the app can derive T-, U-,
L-, or other rectilinear outlines without shape-specific geometry code. For
non-orthogonal plots, provide ordered corner coordinates or enough offsets and
angles to locate each corner. Trapezoids can also be described by the
front/rear widths and both side lengths.


## Steps to Train AI Model

#### floorplan.py
"""Conditional floor plan generator trained on ResPlan (data CC BY 4.0).
Input: apartment outline + front door + room counts.  Output: room polygons.
  python floorplan.py prep   --pkl ResPlan.pkl --split split.json
  python floorplan.py train  --out runs
  python floorplan.py sample --out runs --index 0 --rooms bedroom=3,bathroom=2,kitchen=1,living=1,balcony=1
"""

#### design.py
"""Floor plans from your own requirements. Keep next to floorplan.py.
python design.py --width 10 --depth 12 --door bottom:0.5 --rooms bedroom=2,bathroom=2,kitchen=1,living=1
"""

#### edit.py
"""Change part of a saved design; all other rooms stay exactly as they are.
python edit.py design_1.json --redo 2,3          redraw rooms 2 and 3
python edit.py design_1.json --type 4=storage    rename a room's use
python edit.py design_1.json --remove 5
python edit.py design_1.json --redo 1 --add bathroom   shrink/redraw room 1 to fit a new room
"""

#### planner.py
"""Call the floor plan model from Python or an agent. Keep next to floorplan.py."""

#### How the model works
The model is a small Transformer (14.5M parameters, 8 layers, 6 attention heads, width 384). It works like a text generator, but its “words” describe a floor plan: special markers, 10 room types and 256 coordinate positions.

#### How it was trained
> . Data: ResPlan (CC BY 4.0), real residential plans. 13,052 for training, 1 632 for validation, 1,632 for testing.
> . Preparation: each plan is scaled to a 256 × 256 grid and its room shapes are simplified.
> . Task: predict the next number of a real plan.
> . Variety: plans are randomly rotated and mirrored.
> . Settings: batch size 64, AdamW optimizer, learning rate 0.0004 with warm-up and cosine decay, mixed precision on GPU.
> . Result: the best validation loss was 1.134 at step 10,000 (about 49 epochs). After that the model overfitted, so I use best.pt, not last.pt.

#### How design.py uses the model
> . Converts your sizes in metres to the 256 grid.
> . Loads best.pt.
> . Generates 32 candidate layouts.
> . Discards layouts with a room under 1 m².
> . Scores the rest: coverage - overlap - outside.
> . Saves the best 4 as PNG and JSON.
> '''python design.py --width 12 --depth 14 --door bottom:0.3 --rooms bedroom=3,bathroom=3,kitchen=1,living=1,balcony=2'''

#### How edit.py uses the model
It loads a saved JSON design. Rooms you keep are written into the sequence unchanged, and the model generates only the rooms you ask to redraw or add. New shapes are trimmed so they stay inside the outline and off the kept rooms. It tries 64 times and keeps the best result.

#### `edit.html`
 
A manual editor that runs in the browser and does not use the model. Open a design JSON to move, resize, add or delete rooms, then save it as JSON or PNG. The Streamlit app also includes room-type, remove, redraw, and add actions.

#### auto_fix.py
Find problem rooms, redraw them with edit.py, keep a change only if the plan improves.
python auto_fix.py outputs/design_4.json
python auto_fix.py outputs/design_4.json --weights runs/detect/train/weights/best.pt

#### check.py
Check floor plan JSON, and build/use a YOLO issue detector.

if need to train Yolo (Trained on my side but dataset is not working properly but need to make the dataset more perfect by editing gen function)
python check.py report design_1.json --> exact geometry check -> design_1_fixes.json
python check.py gen --count 1500 --> make unfiltered plans in gen/ to learn from
python check.py dataset gen --> images + YOLO labels in yolo/
python check.py predict design_1.json --weights runs/detect/train/weights/best.pt

#### Files
 
| File | Purpose |
|---|---|
| `floorplan.py` | Data preparation, model, training, test sampling |
| `design.py` | New layouts from your requirements |
| `edit.py` | AI redraw of selected rooms |
| `edit.html` | Manual browser editing |
 
 
## Running Whole App on Window
.\window-run.ps1