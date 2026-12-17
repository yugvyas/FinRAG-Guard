---
version: 1
slug: "app-streamlit-app-py"
primary_target: "app/streamlit_app.py"
related_targets: ["finrag/render.py"]
---

## Scope

The FinRAG-Guard Streamlit app (`app/streamlit_app.py`, HTML from `finrag/render.py`, theme in
`.streamlit/config.toml`). Visitor mode: Operate. Audience: hiring reviewers in a live laptop demo or
README screenshots. Task: ask a 10-K question, read per-claim verdicts, inject a hallucination and
watch it get caught, or check an outside answer. Constraint: stays Streamlit, talks only to the API.

## Direction contract

THESIS: Every claim is a numbered line on a form and the checker ticks its box. Refuses the
category default of a chat answer with coloured highlights and metric tiles.

OWN-WORLD: One dropout ink, cobalt #2340A8, printed on cool white stock #FBFCFE; the ink owns whole
regions (solid sidebar, solid summary band) and tints only from its own ramp. Entries in near-black
#15171C, Public Sans with tabular figures, tracked caps field labels with ink box numbers. State
colours green/red/amber appear only as filled verdict boxes and the risk bar; one black action
colour on pressable buttons.

STORY: The visitor asks (or keeps the default question), reads the answer as checked lines, presses
Inject, sees one line struck and re-entered with its Contradicted box filled and the evidence figure
shown, and believes the checker catches number changes.

FIRST VIEWPORT: Left, the solid ink sidebar: brand, numbered fields 1-5, index note. Main: one lead
sentence, tabs Ask / Sources / Check my own answer, the question field with a black Ask button, the
ink summary band (faithfulness, max risk, flagged, time), then the form lines table: line number,
claim, three verdict box columns, risk ruled bar; contradicted lines open their evidence below.
Inject a hallucination sits directly under the lines.

FORM: The Filing Form, candidate 6 of 7 grounded directions; seed:0453d1c0d657c25a. Raises: verdict
as filled box in a fixed column (exposure record), ink owns regions (zoo map), risk bar length is
the exact score (labanotation), struck original stays on its line (ticket wallet), detail only on
the opened line (streaming wall), one action colour (warm consumer app).

FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance
