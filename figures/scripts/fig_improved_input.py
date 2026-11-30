# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get('NLA_FIG_OUT', os.path.join(HERE, '..', 'build'))
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.default": "regular"})

INK, MUTED, EDGE = "#1a1a1a", "#6b6b6b", "#b9b9c2"
CELL = "#e7e7ee"
COL_FILL, COL_EDGE = "#d8d2f4", "#4a3fb5"
ROW_FILL, ROW_EDGE = "#cfe8e3", "#1d7d74"
JUD_FILL, JUD_EDGE = "#f3e4c4", "#a8720a"
NLA_FILL, NLA_EDGE = "#e9f0e7", "#7e9a7a"
VRB_FILL, VRB_EDGE = "#f2f2f2", "#9a9a9a"
FS, FS_BOX, FS_TITLE = 8, 9, 9

W, H = 6.3, 1.86
fig = plt.figure(figsize=(W, H), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

YC = 1.02

NC, NR, RC, RR = 7, 5, 5, 2
CW, CH, GX, GY, PAD = 0.165, 0.095, 0.035, 0.055, 0.07
GW = NC * CW + (NC - 1) * GX + 2 * PAD
GH = NR * CH + (NR - 1) * GY + 2 * PAD
GX0, GY0 = 0.24, YC - GH / 2


def cell(c, r):
    return GX0 + PAD + c * (CW + GX), GY0 + PAD + r * (CH + GY)


ax.add_patch(FancyBboxPatch((GX0, GY0), GW, GH, boxstyle="round,pad=0,rounding_size=0.05", fc="white", ec=EDGE, lw=0.8, zorder=1))
for c in range(NC):
    for r in range(NR):
        x, y = cell(c, r)
        fill = COL_FILL if c == RC else (ROW_FILL if (r == RR and c < RC) else CELL)
        ax.add_patch(Rectangle((x, y), CW, CH, fc=fill, ec="none", zorder=2))
M = 0.018
x, y = cell(RC, 0)
ax.add_patch(Rectangle((x - M, y - M), CW + 2 * M, NR * CH + (NR - 1) * GY + 2 * M, fc="none", ec=COL_EDGE, lw=0.9, ls=(0, (3, 2)), zorder=4))
x, y = cell(0, RR)
x1, _ = cell(RC - 1, RR)
ax.add_patch(Rectangle((x - M, y - M), x1 + CW - x + M, CH + 2 * M, fc="none", ec=ROW_EDGE, lw=0.9, ls=(0, (3, 2)), zorder=4))
ax.text(GX0 + GW / 2, GY0 + GH + 0.035, "tokens", ha="center", va="bottom", fontsize=FS, color=MUTED)
ax.text(GX0 - 0.07, YC, "layers", ha="center", va="center", fontsize=FS, color=MUTED, rotation=90)
ax.text(GX0, GY0 + GH + 0.2, "language model", ha="left", va="bottom", fontsize=FS_TITLE, color=INK, fontweight="bold")

SX, SW, SCH, SGAP, PGAP = 3.0, 0.3, 0.095, 0.035, 0.075
SH = (NR + 1) * SCH + (NR - 1) * SGAP + PGAP
SY = YC - SH / 2
for i in range(NR):
    ax.add_patch(Rectangle((SX, SY + i * (SCH + SGAP)), SW, SCH, fc=COL_FILL, ec="none", zorder=2))
ax.add_patch(Rectangle((SX - M, SY - M), SW + 2 * M, NR * SCH + (NR - 1) * SGAP + 2 * M, fc="none", ec=COL_EDGE, lw=0.9, ls=(0, (3, 2)), zorder=4))
PY = SY + NR * SCH + (NR - 1) * SGAP + PGAP
ax.add_patch(Rectangle((SX, PY), SW, SCH, fc=ROW_FILL, ec=ROW_EDGE, lw=0.9, ls=(0, (3, 2)), zorder=4))
OUTER = 0.055
ax.add_patch(Rectangle((SX - OUTER, SY - OUTER), SW + 2 * OUTER, SH + 2 * OUTER, fc="none", ec=MUTED, lw=0.7, zorder=1))
ax.text(SX + SW / 2, SY - OUTER - 0.04, "NLA input", ha="center", va="top", fontsize=FS, color=MUTED)

XR = GX0 + GW + 0.03
ax.add_patch(FancyArrowPatch((XR, YC), (SX - OUTER, YC), arrowstyle="-|>", mutation_scale=8, color=COL_EDGE, lw=1.0, shrinkA=0, shrinkB=0, zorder=5))
XM = (XR + SX - OUTER) / 2
ax.text(XM, YC - 0.05, "many layers at\nthe read position", ha="center", va="top", fontsize=FS, color=COL_EDGE, linespacing=1.15)
ax.add_patch(FancyArrowPatch((XR, YC), (SX - OUTER + 0.02, PY + SCH / 2), arrowstyle="-|>", mutation_scale=7, color=ROW_EDGE, lw=1.0, shrinkA=0, shrinkB=0,
                             connectionstyle="arc3,rad=-0.34", zorder=3))
ax.text(SX - OUTER - 0.04, YC + 0.45, "earlier activations, pooled", ha="right", va="bottom", fontsize=FS, color=ROW_EDGE)

BH = 0.42
NX, NW = 3.76, 0.66
ax.add_patch(FancyBboxPatch((NX, YC - BH / 2), NW, BH, boxstyle="round,pad=0,rounding_size=0.05", fc=NLA_FILL, ec=NLA_EDGE, lw=0.8, zorder=2))
ax.text(NX + NW / 2, YC, "NLA", ha="center", va="center", fontsize=FS_BOX, color=INK, fontweight="bold")
ax.add_patch(FancyArrowPatch((SX + SW + OUTER + 0.02, YC), (NX - 0.02, YC), arrowstyle="-|>", mutation_scale=8, color=INK, lw=1.0, shrinkA=0, shrinkB=0, zorder=5))
VX, VW = 4.9, 1.26
ax.add_patch(FancyBboxPatch((VX, YC - BH / 2), VW, BH, boxstyle="round,pad=0,rounding_size=0.05", fc=VRB_FILL, ec=VRB_EDGE, lw=0.8, zorder=2))
ax.text(VX + VW / 2, YC, "Verbalization", ha="center", va="center", fontsize=FS_BOX, color=INK, fontweight="bold")
ax.add_patch(FancyArrowPatch((NX + NW + 0.02, YC), (VX - 0.02, YC), arrowstyle="-|>", mutation_scale=8, color=INK, lw=1.0, shrinkA=0, shrinkB=0, zorder=5))
JW, JH = 0.86, 0.27
JX, JY = VX + (VW - JW) / 2, 0.12
ax.add_patch(FancyBboxPatch((JX, JY), JW, JH, boxstyle="round,pad=0,rounding_size=0.04", fc=JUD_FILL, ec=JUD_EDGE, lw=0.8, zorder=2))
ax.text(JX + JW / 2, JY + JH / 2, "LLM judge", ha="center", va="center", fontsize=FS, color=INK)
ax.add_patch(FancyArrowPatch((VX + VW / 2, YC - BH / 2 - 0.02), (JX + JW / 2, JY + JH + 0.02), arrowstyle="-|>", mutation_scale=7, color=JUD_EDGE, lw=0.9, shrinkA=0, shrinkB=0, zorder=5))
ax.add_patch(FancyArrowPatch((JX - 0.02, JY + JH / 2 + 0.02), (NX + NW / 2, YC - BH / 2 - 0.03), arrowstyle="-|>", mutation_scale=7, color=JUD_EDGE, lw=0.9, ls=(0, (4, 2.5)),
                             shrinkA=0, shrinkB=0, connectionstyle="arc3,rad=-0.24", zorder=3))
ax.text(NX + NW / 2 - 0.12, JY + 0.03, "rewards factual claims", ha="center", va="center", fontsize=FS, color=JUD_EDGE)

p = os.path.join(OUT, "fig_improved_input")
fig.savefig(p + ".pdf", facecolor="white")
fig.savefig(p + ".png", dpi=int(os.environ.get("NLA_FIG_DPI", "200")), facecolor="white")
print("wrote", p)
