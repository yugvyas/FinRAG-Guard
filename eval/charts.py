"""Static SVG charts for the eval report, without a plotting library.

Colours are the validated reference categorical palette (slots in fixed order), with a dark
variant picked by ``prefers-color-scheme``. Light-mode orange, aqua and yellow sit under 3:1
contrast on white, so every series is also named in a legend, the ROC lines differ by dash
pattern, and the report's tables carry the same numbers.
"""

from __future__ import annotations

from collections.abc import Sequence
from html import escape
from typing import Any

FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
SERIES_DARK = ["#338ced", "#e76624", "#00a888", "#d28e05"]
DASHES = ["", "6 4", "2 3", "8 3 2 3"]


def _style(n: int) -> str:
    light = "".join(f".s{i}{{stroke:{c};fill:{c}}}" for i, c in enumerate(SERIES[:n]))
    dark = "".join(f".s{i}{{stroke:{c};fill:{c}}}" for i, c in enumerate(SERIES_DARK[:n]))
    return (
        "<style>"
        f"text{{font-family:{FONT};fill:#191919}}.muted{{fill:#666666}}"
        ".bg{fill:#ffffff}.grid{stroke:#e7e7e7;stroke-width:1}.axis{stroke:#c2c2c2;stroke-width:1}"
        ".ref{stroke:#c2c2c2;stroke-dasharray:4 4}"
        f"{light}"
        # After the series rules, so a line never takes the series fill.
        ".line{fill:none;stroke-width:2}"
        "@media (prefers-color-scheme: dark){text{fill:#efefef}.muted{fill:#9c9c9c}"
        ".bg{fill:#191919}.grid{stroke:#303030}.axis,.ref{stroke:#474747}"
        f"{dark}.line{{fill:none}}}}"
        "</style>"
    )


def roc_chart_svg(curves: dict[str, dict[str, Any]], aucs: dict[str, float] | None = None) -> str:
    """ROC curves: false-positive rate (x) vs true-positive rate (y), up to 4 series."""
    w, h = 560, 410
    left, top, size = 64, 48, 300
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}"'
        ' role="img" aria-label="ROC curves of the checker variants on the test split">',
        _style(len(curves)),
        f'<rect class="bg" width="{w}" height="{h}" rx="8"/>',
        f'<text x="{left}" y="26" font-size="15" font-weight="600">ROC, test split</text>',
    ]
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        x, y = left + t * size, top + size - t * size
        parts += [
            f'<line class="grid" x1="{left}" y1="{y:.1f}" x2="{left + size}" y2="{y:.1f}"/>',
            f'<text class="muted" x="{left - 8}" y="{y + 4:.1f}" font-size="11" '
            f'text-anchor="end">{t:g}</text>',
            f'<text class="muted" x="{x:.1f}" y="{top + size + 18}" font-size="11" '
            f'text-anchor="middle">{t:g}</text>',
        ]
    parts += [
        f'<line class="axis" x1="{left}" y1="{top + size}" x2="{left + size}" y2="{top + size}"/>',
        f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top + size}"/>',
        f'<line class="ref" x1="{left}" y1="{top + size}" x2="{left + size}" y2="{top}"/>',
        f'<text class="muted" x="{left + size / 2}" y="{top + size + 38}" font-size="12" '
        'text-anchor="middle">False-positive rate (supported claims flagged)</text>',
        f'<text class="muted" transform="translate(18 {top + size / 2}) rotate(-90)" '
        'font-size="12" text-anchor="middle">True-positive rate (recall)</text>',
    ]
    for i, c in enumerate(curves.values()):
        pts = " ".join(
            f"{left + fx * size:.1f},{top + size - ty * size:.1f}"
            for fx, ty in zip(c["fpr"], c["tpr"], strict=True)
        )
        dash = f' stroke-dasharray="{DASHES[i]}"' if DASHES[i] else ""
        parts.append(f'<polyline class="line s{i}"{dash} points="{pts}"/>')
    # Legend to the right of the plot: swatch line + name (+ AUROC).
    lx, ly = left + size + 20, top + 8
    for i, name in enumerate(curves):
        y = ly + i * 40
        dash = f' stroke-dasharray="{DASHES[i]}"' if DASHES[i] else ""
        auc = f"AUROC {aucs[name]:.3f}" if aucs and name in aucs else ""
        parts += [
            f'<line class="line s{i}"{dash} x1="{lx}" y1="{y}" x2="{lx + 24}" y2="{y}"/>',
            f'<text x="{lx + 32}" y="{y + 4}" font-size="12">{escape(name)}</text>',
            f'<text class="muted" x="{lx + 32}" y="{y + 19}" font-size="11">{auc}</text>',
        ]
    parts.append("</svg>")
    return "\n".join(parts)


def bar_chart_svg(bars: Sequence[tuple[str, float, int]]) -> str:
    """Horizontal bars of the share flagged per claim type. Real and paraphrased sentences
    (lower is better) come first in one colour; corruptions (higher is better) in another."""
    positives = {"none", "paraphrase"}
    names = {"none": "real sentence", "paraphrase": "paraphrase"}
    w, row, gap_group = 600, 30, 34
    left, top, span = 168, 70, 330
    h = top + row * len(bars) + gap_group + 40
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}"'
        ' role="img" aria-label="Share of claims flagged per claim type on the test split">',
        _style(2),
        f'<rect class="bg" width="{w}" height="{h}" rx="8"/>',
        '<text x="20" y="26" font-size="15" font-weight="600">Share flagged per claim type, '
        "test split</text>",
        '<rect class="s1" x="20" y="40" width="12" height="12" rx="2"/>',
        '<text class="muted" x="38" y="50" font-size="12">supported claims: false flags, '
        "lower is better</text>",
        '<rect class="s0" x="300" y="40" width="12" height="12" rx="2"/>',
        '<text class="muted" x="318" y="50" font-size="12">corrupted claims: recall, '
        "higher is better</text>",
    ]
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = left + t * span
        parts += [
            f'<line class="grid" x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{h - 34}"/>',
            f'<text class="muted" x="{x:.1f}" y="{h - 16}" font-size="11" '
            f'text-anchor="middle">{t:.0%}</text>',
        ]
    y = top
    seen_negative = False
    for name, value, n in bars:
        if name not in positives and not seen_negative:
            seen_negative = True
            y += gap_group - row // 2
        cls = "s1" if name in positives else "s0"
        bw = max(value * span, 1.5)
        parts += [
            f'<text x="{left - 10}" y="{y + 15}" font-size="12" text-anchor="end">'
            f"{escape(names.get(name, name.replace('_', ' ')))} "
            f'<tspan class="muted" font-size="11">n={n}</tspan></text>',
            # 4px rounded data end; the square left edge sits on the baseline.
            f'<path class="{cls}" d="M{left},{y + 4} h{bw - 4:.1f} q4,0 4,4 v12 q0,4 -4,4 '
            f'h-{bw - 4:.1f} z"/>',
            f'<text x="{left + bw + 6:.1f}" y="{y + 15}" font-size="12">{value:.0%}</text>',
        ]
        y += row
    parts.append(f'<line class="axis" x1="{left}" y1="{top - 6}" x2="{left}" y2="{h - 34}"/>')
    parts.append("</svg>")
    return "\n".join(parts)
