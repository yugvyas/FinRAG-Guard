---
name: FinRAG-Guard
description: Claim checker for 10-K answers, laid out as a filing form printed in one cobalt ink.
colors:
  ink: "#2340A8"
  ink-deep: "#1B348F"
  ink-rule: "#5C73C4"
  ink-light: "#A9BBF2"
  ink-select: "#C9D2EE"
  ink-tint: "#D9E0F5"
  ink-wash: "#EEF1FA"
  stock: "#FBFCFE"
  paper-white: "#FFFFFF"
  entry: "#15171C"
  entry-pressed: "#2E3240"
  muted: "#4A5168"
  supported: "#1E7A46"
  contradicted: "#C2321F"
  unverifiable: "#A86F00"
  conflict-wash: "#FBD5CE"
  conflict-text: "#8E1F10"
typography:
  display:
    fontFamily: "Public Sans, system-ui, sans-serif"
    fontSize: "30px"
    fontWeight: 800
    lineHeight: 1.15
    letterSpacing: "-0.02em"
    fontFeature: "\"tnum\" 1"
  headline:
    fontFamily: "Public Sans, system-ui, sans-serif"
    fontSize: "23px"
    fontWeight: 800
    lineHeight: 1.2
    letterSpacing: "-0.01em"
  title:
    fontFamily: "Public Sans, system-ui, sans-serif"
    fontSize: "17px"
    fontWeight: 800
  body:
    fontFamily: "Public Sans, system-ui, sans-serif"
    fontSize: "15.5px"
    fontWeight: 400
    lineHeight: 1.5
    fontFeature: "\"tnum\" 1"
  lead:
    fontFamily: "Public Sans, system-ui, sans-serif"
    fontSize: "16px"
    fontWeight: 400
    lineHeight: 1.55
  detail:
    fontFamily: "Public Sans, system-ui, sans-serif"
    fontSize: "14px"
    fontWeight: 400
    lineHeight: 1.55
  tab:
    fontFamily: "Public Sans, system-ui, sans-serif"
    fontSize: "15px"
    fontWeight: 600
  label:
    fontFamily: "Public Sans, system-ui, sans-serif"
    fontSize: "11px"
    fontWeight: 700
    letterSpacing: "0.08em"
rounded:
  form: "0px"
  widget: "2px"
spacing:
  column-gap: "8px"
  line: "13px"
  cell: "18px"
  tab-gap: "28px"
components:
  button-primary:
    backgroundColor: "{colors.entry}"
    textColor: "{colors.paper-white}"
    rounded: "{rounded.widget}"
    padding: "0 22px"
    height: "44px"
  button-primary-hover:
    backgroundColor: "{colors.entry-pressed}"
    textColor: "{colors.paper-white}"
  button-secondary:
    backgroundColor: "transparent"
    textColor: "{colors.entry}"
    rounded: "{rounded.widget}"
    height: "40px"
  button-secondary-hover:
    backgroundColor: "{colors.ink-wash}"
    textColor: "{colors.entry}"
  sidebar:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.paper-white}"
  summary-band:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.paper-white}"
    typography: "{typography.display}"
    rounded: "{rounded.form}"
    padding: "12px 18px 14px"
  verdict-box:
    backgroundColor: "{colors.paper-white}"
    rounded: "{rounded.form}"
    size: "22px"
  verdict-box-contradicted:
    backgroundColor: "{colors.contradicted}"
    textColor: "{colors.paper-white}"
    rounded: "{rounded.form}"
    size: "22px"
  form-line:
    textColor: "{colors.entry}"
    typography: "{typography.body}"
    padding: "13px 0"
  form-line-open:
    backgroundColor: "{colors.ink-wash}"
    textColor: "{colors.entry}"
  field-label:
    textColor: "{colors.ink}"
    typography: "{typography.label}"
  tab-active:
    textColor: "{colors.entry}"
    typography: "{typography.tab}"
---

# Design System: FinRAG-Guard

## Overview

**Creative North Star: "The Filing Form"**

Every claim is a numbered line on a form and the checker ticks its box. The page is a printed government-style form: one dropout ink, cobalt, on cool white stock, with near-black entries written into it. The ink owns whole regions (the solid sidebar and the solid summary band) and otherwise appears only as rules, box numbers, column heads and field labels. Nothing floats, glows or rounds off; structure comes from ruled lines, fixed columns and tabular figures.

Density is that of a working form, not a dashboard: one lead sentence, three tabs, a question field, a four-cell summary band, then the form lines table (line number, claim, three verdict box columns, a risk bar ruled in tenths). Detail lives only on the opened line. The answer is read as checked lines first; the prose answer sits collapsed underneath.

The system rejects the category default of a chat answer with coloured highlights and metric tiles. State colour is a scarce instrument reserved for the verdict, and there is exactly one action colour.

**Key Characteristics:**
- One cobalt dropout ink on cool white stock; the ink fills the sidebar and the summary band.
- Every claim is a numbered form line with three fixed verdict box columns and a ruled risk bar.
- Square form geometry; only Streamlit's own widgets carry a 2px radius.
- Public Sans with tabular figures throughout; tracked caps 11px labels for fields and column heads.
- State colours appear only where a verdict is being stated.
- One authored motion: the catch, when an injected change is struck and flagged.
- Code-led: no raster assets ship; marks are drawn with CSS-masked SVG.

## Colors

One ink and its own ramp, near-black entries, and three state colours held in reserve.

### Primary
- **Cobalt Dropout Ink** (ink): the sidebar ground, the summary band, every rule under the tab list and table heads (1.5px), line and source numbers, field and column labels, the risk bar's empty track tint, focus outlines and the text caret.
- **Deep Ink** (ink-deep): the sidebar's secondary ground (Streamlit widget fills inside the sidebar).
- **Ink Rule** (ink-rule): sidebar widget borders.
- **Light Ink** (ink-light): the sidebar's interactive accent (slider and toggle fill on the ink ground).
- **Ink Select** (ink-select): text selection on the main page and the theme's widget border colour.
- **Ink Tint** (ink-tint): the 1px rule between form lines, the risk bar track, secondary-button press.
- **Ink Wash** (ink-wash): hover and open state of a form line, the opened detail panel, the altered line's ground, secondary-button hover, and Streamlit's secondary background.

### Secondary
- **Entry Black** (entry): all entries (claims, values, matched figures) and the one action colour on pressable primary buttons.
- **Pressed Entry** (entry-pressed): primary-button hover. Active goes to pure black.

### Tertiary (state, reserved)
- **Supported Green** (supported), **Contradicted Red** (contradicted), **Unverifiable Amber** (unverifiable): fill the one checked verdict box per line, colour the underline and mark of each sentence in the collapsed full answer and the mobile verdict word. Contradicted red alone also colours a hot risk value and bar, the ALTERED label and the word "mismatch" in the numbers table.
- **Conflict Wash / Conflict Text** (conflict-wash, conflict-text): the single filled mark on the evidence figure a mismatched number was compared with.

### Neutral
- **Cool White Stock** (stock): the page ground.
- **Paper White** (paper-white): text on the ink and on primary buttons, empty verdict box interiors, the numbers table ground, drawn marks inside filled boxes.
- **Muted Slate** (muted): lead text, inactive tabs, step notes, facts lines and empty-state lines.

### Named Rules
**The Dropout Ink Rule.** Structure is printed in one ink and its own ramp only. A new surface takes cobalt for rules, numbers and labels, and tints only from the ink ramp; it never introduces a second structural hue.

**The Reserved State Rule.** Green, red and amber state a verdict and nothing else. They never decorate, never mark a section and never tint a container. A matched figure is bold entry black with a 2px ink underline, not green.

**The One Action Rule.** Pressable primary actions (Ask, Inject a hallucination, Check answer) are entry black with white text. The ink is never a button colour.

## Typography

**Display Font:** Public Sans (with system-ui, sans-serif)
**Body Font:** Public Sans (with system-ui, sans-serif)

**Self-hosted:** Public Sans (Latin subset, variable weight 400-800, SIL OFL 1.1 with its licence beside it) is served from `app/static/fonts/` via `server.enableStaticServing` and `[[theme.fontFaces]]`, so the face holds offline; system-ui is the fallback.

**Character:** A single civic grotesque doing every job, the US federal design system's face, set with tabular figures so columns of numbers align like a ledger. Hierarchy comes from weight (800 for values, 700 for labels) rather than from a second family.

### Hierarchy
- **Display** (800, 30px, 1.15, -0.02em): the four summary band values only.
- **Headline** (800, 23px, 1.2, -0.01em): the FinRAG-Guard name plate in the sidebar.
- **Title** (800, 17px): sub-section heads inside a tab, such as "Context used".
- **Body** (400, 15.5px, 1.5): claim text on form lines. The collapsed full answer uses the same size at 1.75 line height, capped at 75ch.
- **Lead** (400, 16px, 1.55, muted, max 70ch): the one sentence above the tabs; bold words in it switch to entry black.
- **Tab** (600, 15px): tab names.
- **Detail** (400, 14px, 1.55): the opened line's reasons, evidence and numbers table.
- **Label** (700, 11px, 0.08em, uppercase): sidebar field labels, summary band names, column heads, detail section heads, the ALTERED label.

### Named Rules
**The Tabular Figures Rule.** `font-variant-numeric: tabular-nums` is set on the whole app. Every figure on the page aligns in columns.

**The Field Label Rule.** Tracked caps appear only as the label of a field, a column, a value or a detail section. They are never an eyebrow over a heading.

## Layout

The main column is capped at 1180px with 2.2rem top and 4rem bottom padding; the sidebar stays a solid ink panel on the left. The main page runs top to bottom: lead sentence, tabs, question field with its button on the same row (6:1 columns, bottom aligned), summary band, form lines, the injection step note and its buttons (2:2:5 columns), then the collapsed full answer.

The summary band is a four-column grid split by 1px white rules at 28% opacity. Form lines are a six-column grid: 52px line number, flexible claim, 92px / 104px / 104px verdict box columns, 150px risk, with an 8px column gap and 13px vertical padding. Source lines use 64px, flexible, 110px, 110px. The opened detail indents 64px so it hangs under the claim text. Tabs sit 28px apart.

The sidebar numbers its fields with a CSS counter: each field label gets a 17px white-outlined box holding its number and a 1px rule (white at 28%) above it.

At 760px and below: the summary band becomes two by two, column heads hide, form lines collapse to a 40px number column and the claim, verdict box columns hide and are replaced by a verdict word with its small filled box under the claim, the risk bar moves under the claim, and the detail indent drops to 14px.

## Elevation & Depth

The system is flat. No shadows exist anywhere. Depth is conveyed by ink coverage (solid ink regions sit forward), by ruled lines (1.5px ink for structural rules, 1px ink tint between lines) and by the ink wash that marks an open or hovered line.

### Named Rules
**The Printed Flat Rule.** Nothing casts a shadow. A surface that needs to read as raised is filled with ink or washed with the ink wash instead.

## Shapes

Everything the app draws is square: the summary band, form lines, verdict boxes, detail panels and the numbers table have no radius. Streamlit's own widgets (inputs, selects, buttons) take a near-square 2px radius from the theme. Borders are 1.5px for structural rules and boxes, 1px for dividers. The risk bar is an 8px rule divided into tenths by 1px white ticks, so its length reads as the exact score. Marks (check, cross, question, chevron) are 2.4px-stroke drawn SVG painted through CSS masks in `currentColor`.

## Components

### Buttons
Blunt and pressable, like a stamp.
- **Shape:** near-square (2px).
- **Primary:** entry black with white 700 text, 44px minimum height, 22px side padding. Used for Ask, Inject a hallucination / Inject another, and Check answer.
- **Hover / Active:** hover darkens to pressed entry; active goes to pure black. Focus is a 2px ink outline offset 2px.
- **Secondary:** transparent with a 1.5px entry-black border and entry text, 40px minimum height; hover fills ink wash, press fills ink tint. Used for Back to the original.

### Summary Band
- **Style:** a solid ink strip of four cells (Faithfulness, Max risk, Flagged, Time), each a tracked caps label over a display value in white. Each cell carries a title explaining the measure.

### Form Lines (signature)
The claim table. Each line is a native `<details>` row.
- **Line number:** 800 weight in ink, preceded by an ink chevron that rotates 90 degrees when the line opens (0.18s).
- **Verdict boxes:** three 22px square boxes with 1.5px ink borders in fixed columns (Supported, Contradicted, Unverifiable); only the claim's verdict box is filled, in its state colour, with a white drawn mark. A screen-reader label states the verdict and risk.
- **Risk:** the score in 700 entry black over the ruled bar filled in entry black; when the line is contradicted or over threshold both turn contradicted red.
- **States:** hover and open fill ink wash; contradicted lines start open.
- **Detail:** ink wash panel with tracked caps heads (Why, Best evidence, Numbers), source numbers in ink, claim figures in evidence marked bold entry black with a 2px ink underline, the one conflicting evidence figure filled with conflict wash, and a numbers table with an ink-ruled head on white.

### The Catch (signature motion)
When an injection alters a line, the original stays on its line struck through (1.5px strike), an ALTERED label in red names the change, and the new text follows. Once, on render: the strike draws across (0.55s), the contradicted box fills (0.25s, at 0.5s), its mark scales in (0.3s, at 0.62s), and the risk bar runs out (0.7s, at 0.7s), all on cubic-bezier(.16,1,.3,1). Under `prefers-reduced-motion: reduce` all four animations and the chevron transition are off.

### Inputs / Fields
- **Style:** Streamlit inputs with the theme's 2px radius and ink-select border; text at 16px.
- **Sidebar fields:** white tracked caps labels with a white-outlined number box, separated by white rules; toggles for checker signals use sentence-case 14px labels.

### Navigation
- **Tabs:** Ask / Sources / Check my own answer, 600 15px in muted, 28px apart over a 1.5px ink rule. Hover goes to entry; the selected tab is entry with a 3px ink underline sitting on the rule.

## Do's and Don'ts

### Do:
- **Do** build every new structure from the ink: 1.5px ink rules, ink numbers, 11px tracked caps ink labels.
- **Do** show a verdict as a filled box in a fixed column with its drawn mark and a screen-reader label, never by colour alone.
- **Do** make the risk bar's length the exact score, ruled in tenths.
- **Do** keep detail on the opened line only; open contradicted lines by default.
- **Do** draw marks as URL-encoded SVG data URIs applied through CSS masks, since Streamlit's `st.html` sanitizer strips inline `<svg>` and drops any `<style>` whose text contains `<`.
- **Do** restart the UI server after editing `finrag/render.py` or `finrag/app.css`; imported modules are cached.
- **Do** target Streamlit 1.68 tabs as `[data-testid="stTab"]`.
- **Do** keep `.streamlit/config.toml` colours in step with the `:root` tokens in `finrag/app.css` and the constants in `finrag/render.py`.

### Don't:
- **Don't** use green, red or amber anywhere a verdict is not being stated.
- **Don't** colour a button in the ink or a state colour; primary actions are entry black.
- **Don't** add shadows, colour gradients or rounded cards; the form is flat and square. (Gradients used as drawing tools, the risk bar's tenth ticks and the strike line, are part of the form.)
- **Don't** use a glyph or emoji where a drawn mark belongs.
- **Don't** put tracked caps above a heading as an eyebrow; they label fields, columns and values only.
- **Don't** add motion beyond the catch and the chevron, and never without the reduced-motion rule.
