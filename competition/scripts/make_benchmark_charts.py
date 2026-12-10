#!/usr/bin/env python3
"""Publication-grade benchmark charts for the White Circle ft-inkling submission.

Every suite value is read from the canonical receipt
(competition/inkling2/runs/final_package/CANONICAL_SCORES.json); the diagnostic panels read the
verified receipts named in DIAGNOSTICS below. Nothing is typed twice and nothing is invented.

    python3 competition/scripts/make_benchmark_charts.py [--scores PATH] [--out DIR]

Outputs (300 DPI PNG, bbox_inches='tight', pad_inches=0.25):
    hero_benchmark_comparison.png   14.0 x 6.2 in
    engineering_diagnostics.png     14.0 x 5.6 in
    multichallenge_audit.png        14.0 x 5.4 in
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle, FancyBboxPatch
import numpy as np

# ---------------------------------------------------------------- palette / style
CANVAS = "#FAF9F6"
PANEL = "#FFFFFF"
BORDER = "#E5E7EB"
INK = "#111827"
MUTED = "#6B7280"
GRID = "#E5E7EB"

C_STOCK = "#94A3B8"   # Stock RTX Slate
C_MERGED = "#2563EB"  # v2b-merged B200 Cobalt
C_REPRO = "#0D9488"   # v2b-repro RTX Teal
C_GAIN = "#059669"    # Emerald
C_ROSE = "#E11D48"    # Rose
C_AMBER = "#D97706"

MONO = "DejaVu Sans Mono"
SANS = "DejaVu Sans"

plt.rcParams.update({
    "font.family": SANS,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.edgecolor": BORDER,
    "savefig.facecolor": CANVAS,
    "figure.facecolor": CANVAS,
})

# ---------------------------------------------------------------- verified diagnostics
# Sources (all repo-relative or HF paths already cited in CANONICAL_SCORES.json):
#   merge integrity  -> ayushchinmay/v7-stage1:outputs/freeze-audit/v2b_integrity.json,
#                       outputs/v2b-final-rtx/merge_integrity.json
#   truncation floor -> runs/merge_forensics.json (wc measured_total 1.7452 / det 1.7454)
#   v8-SMPO RNE      -> runs/FREEZE2_AUDIT.md  (measured total 0.1172)
#   weight sweep     -> ayushchinmay/v7-stage1:outputs/v2b-weight-sweep/{wise_070,deep_focus}/repo.json
#   v6-SFT           -> phase1/V6_SFT_RESULT.md (Repo /50 = 6, cutoff 68%)
#   MC audit         -> runs/V10_MC_GRADER_AUDIT.md; outputs/v10-rft-wc/mc_v10_{stockgrader_,}summary.json
DIAGNOSTICS = {
    "fro_blocks": {
        "labels": ["0–5", "6–17", "18–23", "Total"],
        "v2b_merged": [0.4734, 1.1304, 1.2098, 1.7221],
        "v2b_repro": [0.4769, 1.1355, 1.1841, 1.7085],
        "truncation_floor": 1.7452,
        "v8_smpo_rne": 0.1172,
    },
    "repo_ledger": {
        # solved / 50, then loop-or-cutoff rate (%)
        "v2b": (35, 0.0),
        "wise_070": (17, 22.0),
        "deep_focus": (11, 26.0),
        "v6_sft": (6, 68.0),
        "stock": (11, 50.0),
    },
    "mc_audit": {
        "unguarded": [59.40, 55.12, 47.37],
        "strict": [55.64, 48.43, 40.60],
        "cutoff": [8.27, 15.35, 15.41],
    },
}


# ---------------------------------------------------------------- helpers
def frame(fig):
    """Crisp hairline border around the outer canvas (reads on light and dark themes)."""
    fig.add_artist(Rectangle((0.004, 0.006), 0.992, 0.988, transform=fig.transFigure,
                             fill=False, edgecolor=BORDER, linewidth=1.4, zorder=100))


def panel(ax):
    ax.set_facecolor(PANEL)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BORDER)
        ax.spines[side].set_linewidth(1.2)
    ax.tick_params(length=0)


def title(ax, main, sub=None):
    ax.set_title(main, loc="left", fontsize=13, fontweight="bold", color=INK, pad=14 if sub else 8)
    if sub:
        ax.text(0.0, 1.015, sub, transform=ax.transAxes, fontsize=9.2, color=MUTED,
                ha="left", va="bottom")


def footnote(fig, text):
    fig.text(0.012, 0.012, text, fontsize=8.2, color=MUTED, ha="left", va="bottom", family=SANS)


def load_scores(path):
    d = json.loads(Path(path).read_text())
    s = d["suites"]
    def tri(key, sub):
        a = s[key][sub]
        return a
    return d, s


def pct_stats(node, denom):
    """(mean_pct, sd_pct) from a three_seed block, else (value_pct, None)."""
    ts = node.get("three_seed")
    if ts:
        return ts["mean_pct"], (ts["sd"] / denom * 100.0 if ts.get("sd") is not None else None)
    if "per_seed_pct" in node:
        vals = [float(v) for v in node["per_seed_pct"]]
        if len(vals) > 1:
            return float(np.mean(vals)), float(np.std(vals, ddof=1))
        return vals[0], None
    for k in ("mean_pct", "pct", "success_pct"):
        if k in node:
            return float(node[k]), None
    raise KeyError(f"no pct in {node}")


# ---------------------------------------------------------------- chart 1
def chart_hero(scores, outdir):
    s = scores["suites"]

    # rows are (label, stock%, stock_sd, merged%, merged_sd, repro%, repro_sd);
    # repro% is None where v2b-repro was not run (bar left blank, never back-filled).
    def std_row(key, denom, label):
        st, mg, rp = s[key]["stock"], s[key]["v2b_merged"], s[key]["v2b_repro"]
        sp, ssd = pct_stats(st, denom)
        mp, msd = pct_stats(mg, denom)
        rpp, rsd = pct_stats(rp, denom)
        return (label, sp, ssd, mp, msd, rpp, rsd)

    rows = [
        std_row("coding_24", 24, "Coding /24 (3 seeds)"),
    ]
    # MBPP+ /378 — matched RTX for both arms; v2b-repro NOT run
    mb = s["mbpp_plus_378"]
    rows.append(("MBPP+ /378 (p<1e-6)", float(mb["stock"]["plus"]["pct"]), None,
                 float(mb["v2b_merged"]["plus"]["pct"]), None, None, None))
    rows.append(std_row("humaneval_plus_164", 164, "HumanEval+ /164 (p=1.1e-5)"))
    # CRUXEval /800 (this campaign) — matched RTX for both arms; v2b-repro NOT run
    for key, label in (("cruxeval_i_800", "CRUXEval-I /800 (p=2.4e-5)"),
                       ("cruxeval_o_800", "CRUXEval-O /800 (p=0.0135)")):
        node = s[key]
        rows.append((label, float(node["stock"]["pct"]), None,
                     float(node["v2b_merged"]["pct"]), None, None, None))
    # Basic Security /95 — zero-shot, matched RTX for both arms; v2b-repro NOT run
    sec = s["basic_security_95"]
    sec_sp = 100.0 * sec["stock"]["total"]["pass"] / sec["stock"]["total"]["scored"]
    sec_mp = 100.0 * sec["v2b_merged"]["total"]["pass"] / sec["v2b_merged"]["total"]["scored"]
    rows.append(("Basic Security /95 (zero-shot, p=0.039)", sec_sp, None, sec_mp, None, None, None))
    rows.append(std_row("panel_60", 60, "Panel /60 (3 seeds)"))
    # Multi-IF canonical stores conversation-level pass PERCENTAGES
    mi = s["multi_if_50"]
    rows.append(("Multi-IF /50 (Strict)", float(mi["stock"]["rtx_matched"]["strict"]), None,
                 float(mi["v2b_merged"]["strict"]), None, float(mi["v2b_repro"]["strict"]), None))
    # MultiChallenge /266 strict empty-as-fail
    mc = s["multichallenge_266"]
    rows.append(("MultiChallenge /266 (Strict)", float(mc["stock"]["pct"]), None,
                 float(mc["v2b_merged"]["pct"]), None, float(mc["v2b_repro"]["pct"]), None))
    variants = [std_row("repo_50", 50, "Repo /50 †")]

    fig, (axL, axR) = plt.subplots(
        1, 2, figsize=(14, 6.9), gridspec_kw={"width_ratios": [1.42, 1.0], "wspace": 0.30})
    fig.patch.set_facecolor(CANVAS)
    panel(axL); panel(axR)

    # ---------------- LEFT: grouped horizontal bars
    all_rows = rows + [None] + variants     # None = divider slot
    ypos, labels = [], []
    y = 0.0
    for r in all_rows:
        if r is None:
            y += 0.55
            continue
        ypos.append(y); labels.append(r[0]); y += 1.0
    height = 0.235
    offs = [height * 1.4, 0.0, -height * 1.4]

    for i, r in enumerate([x for x in all_rows if x]):
        _, sp, ssd, mp, msd, rpp, rsd = r
        yy = ypos[i]
        for off, val, sd, colour in zip(offs, (sp, mp, rpp), (ssd, msd, rsd),
                                         (C_STOCK, C_MERGED, C_REPRO)):
            if val is None:
                continue
            axL.barh(yy + off, val, height=height, color=colour, zorder=3,
                     edgecolor="none")
            if sd:  # ±1 SD whisker (3-seed bars only)
                axL.errorbar(val, yy + off, xerr=sd, fmt="none", ecolor=INK if colour == C_STOCK else "#0F172A",
                             elinewidth=1.1, capsize=2.6, capthick=1.1, zorder=4, alpha=0.75)
            if val >= 15:
                axL.text(val - 0.8, yy + off, f"{val:.1f}", va="center", ha="right",
                         fontsize=8.4, family=MONO, color=(INK if colour == C_STOCK else "white"), zorder=5)
            else:
                axL.text(val + 1.6, yy + off, f"{val:.1f}", va="center", ha="left",
                         fontsize=8.4, family=MONO, color="#1F2937", zorder=5)

    # divider between zero-overlap and held-out template variants
    ydiv = (ypos[-2] + ypos[-1]) / 2.0
    axL.axhline(ydiv, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)), alpha=0.55, zorder=2)
    axL.text(50.0, ydiv - 0.18, "held-out template variants →", fontsize=7.6, color=MUTED,
             ha="center", va="top", style="italic")

    axL.set_yticks(ypos)
    axL.set_yticklabels(labels, fontsize=9.0, color=INK)
    axL.invert_yaxis()
    axL.set_xlim(0, 100)
    axL.set_ylim(max(ypos) + 0.75, -0.85)
    axL.set_xticks(range(0, 101, 20))
    axL.set_xticklabels([f"{t}%" for t in range(0, 101, 20)], fontsize=8.6)
    axL.grid(axis="x", color=GRID, linestyle=(0, (3, 4)), linewidth=0.8, zorder=1)
    axL.set_axisbelow(True)
    axL.set_xlabel("pass rate (%)", fontsize=9)
    title(axL, "Zero-overlap suites, matched RTX PRO 6000",
          "pass rate by suite · whiskers ±1 SD (seeds 37 / 107 / 271) · paired McNemar p in the label")

    handles = [Patch(facecolor=C_STOCK, label="Stock Inkling-2-Mini (RTX)"),
               Patch(facecolor=C_MERGED, label="v2b-merged (champion)"),
               Patch(facecolor=C_REPRO, label="v2b-repro (RTX reproduction)")]
    axL.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, -0.185), ncol=3,
               frameon=False, fontsize=8.4, handlelength=1.1, columnspacing=1.4,
               handletextpad=0.5)

    # ---------------- RIGHT: Stock -> repro dumbbell + champion diamond
    names, svals, rvals, mvals = [], [], [], []
    for r in rows + variants:
        names.append(r[0]); svals.append(r[1]); mvals.append(r[3]); rvals.append(r[5])
    yy = np.arange(len(names))[::-1]

    for y0, sv, rv in zip(yy, svals, rvals):
        if rv is None:                       # no repro arm -> stock point only
            axR.scatter([sv], [y0], s=58, color=C_STOCK, zorder=4, edgecolor=PANEL, linewidth=1.4)
            continue
        axR.plot([sv, rv], [y0, y0], color="#CBD5E1", linewidth=2.6, zorder=2,
                 solid_capstyle="round")
        axR.scatter([sv], [y0], s=58, color=C_STOCK, zorder=4, edgecolor=PANEL, linewidth=1.4)
        axR.scatter([rv], [y0], s=58, color=C_REPRO, zorder=4, edgecolor=PANEL, linewidth=1.4)

    axR.scatter(mvals, yy, s=52, marker="D", color=C_MERGED, zorder=5,
                edgecolor=PANEL, linewidth=1.2)

    # delta pills (repro - stock) — gain Emerald, regression Rose
    for y0, sv, rv in zip(yy, svals, rvals):
        if rv is None:
            continue
        d = rv - sv
        gain = d >= 0
        colour = C_GAIN if gain else C_ROSE
        txt = f"{'+' if gain else '−'}{abs(d):.1f} pp"
        hi, lo = max(sv, rv), min(sv, rv)
        if hi <= 80:
            axR.annotate(txt, xy=(hi, y0), xytext=(hi + 3.0, y0), va="center", ha="left",
                         fontsize=8.4, family=MONO, color="white",
                         bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.45", facecolor=colour,
                                   edgecolor="none"), zorder=6)
        else:  # keep the pill inside the 0–100 frame when the pair sits at the top end
            axR.annotate(txt, xy=(lo, y0), xytext=(lo - 3.0, y0), va="center", ha="right",
                         fontsize=8.4, family=MONO, color="white",
                         bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.45", facecolor=colour,
                                   edgecolor="none"), zorder=6)

    axR.set_yticks(yy)
    axR.set_yticklabels(names, fontsize=9.0, color=INK)
    axR.set_xlim(0, 100)
    axR.set_ylim(-0.9, len(names) - 0.35)
    axR.set_xticks(range(0, 101, 20))
    axR.set_xticklabels([f"{t}%" for t in range(0, 101, 20)], fontsize=8.6)
    axR.grid(axis="x", color=GRID, linestyle=(0, (3, 4)), linewidth=0.8, zorder=1)
    axR.set_axisbelow(True)
    axR.set_xlabel("pass rate (%)", fontsize=9)
    title(axR, "Reproduction shift, Stock → v2b-repro",
          "diamond = champion · blank = repro not run")

    axR.legend(handles=[Patch(facecolor=C_STOCK, label="Stock"),
                        Patch(facecolor=C_REPRO, label="v2b-repro"),
                        plt.Line2D([], [], marker="D", linestyle="", color=C_MERGED, markersize=6,
                                   label="v2b-merged (champion)")],
               loc="lower right", bbox_to_anchor=(1.0, -0.185), ncol=3, frameon=False,
               fontsize=8.4, handlelength=1.1, columnspacing=1.4, handletextpad=0.5)

    frame(fig)
    footnote(fig,
             "Hardware: Stock and v2b-repro on one RTX PRO 6000 (96 GB), T=0, seeds 37/107/271 where marked; "
             "v2b-merged is the B200 champion (matched RTX for MBPP+ / Basic Security), never blended.\n"
             "† Repo /50 = held-out template variants (256/510 data rows share instruction grams), not independent.\n"
             "CRUXEval-O/-I: 800 tasks each, official prompts, T=0 / 1024 tok / seed 37, graded locally (py3.13).\n"
             "Whiskers only where 3 seeds exist. v2b-repro NOT run on MBPP+ /378, Basic Security /95 or CRUXEval (cells blank).")
    fig.subplots_adjust(left=0.175, right=0.985, top=0.865, bottom=0.245)
    p = Path(outdir) / "hero_benchmark_comparison.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.25, facecolor=CANVAS)
    _report_bbox(fig, p.name)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- chart 2
def chart_engineering(outdir):
    d = DIAGNOSTICS["fro_blocks"]
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14, 5.6),
                                   gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.26})
    fig.patch.set_facecolor(CANVAS)
    panel(axL); panel(axR)

    x = np.arange(len(d["labels"]))
    w = 0.34
    axL.bar(x - w / 2, d["v2b_merged"], w, color=C_MERGED, zorder=3, label="v2b-merged (B200)")
    axL.bar(x + w / 2, d["v2b_repro"], w, color=C_REPRO, zorder=3, label="v2b-repro (RTX)")
    for xi, a, b in zip(x, d["v2b_merged"], d["v2b_repro"]):
        axL.text(xi - w / 2, a + 0.05, f"{a:.3f}", ha="center", va="bottom", fontsize=8.2, family=MONO)
        axL.text(xi + w / 2, b + 0.05, f"{b:.3f}", ha="center", va="bottom", fontsize=8.2, family=MONO)

    axL.axhline(d["truncation_floor"], color=C_ROSE, linewidth=1.6, linestyle=(0, (5, 3)), zorder=4)
    axL.text(-0.46, d["truncation_floor"] + 0.09, "bitwise-truncation noise floor 1.745",
             ha="left", va="bottom", fontsize=8.0, color=C_ROSE, family=MONO)
    axL.axhline(d["v8_smpo_rne"], color=C_GAIN, linewidth=1.6, linestyle=(0, (5, 3)), zorder=4)
    axL.text(-0.46, d["v8_smpo_rne"] + 0.09, "v8-SMPO clean RNE 0.117",
             ha="left", va="bottom", fontsize=8.0, color=C_GAIN, family=MONO)

    axL.set_xticks(x); axL.set_xticklabels(d["labels"], fontsize=9.2, color=INK)
    axL.set_xlabel("attention block range", fontsize=9)
    axL.set_ylabel(r"$\Vert \Delta W \Vert_F$", fontsize=10)
    axL.set_ylim(0, 5); axL.set_yticks(range(0, 6))
    axL.grid(axis="y", color=GRID, linestyle=(0, (3, 4)), linewidth=0.8, zorder=1)
    axL.set_axisbelow(True)
    title(axL, "Merge integrity: Frobenius shift by block",
          "120/120 attention keys · 0 non-attention or quantized changes")
    axL.legend(loc="upper left", bbox_to_anchor=(0.0, -0.135), ncol=2, frameon=False,
               fontsize=8.4, handlelength=1.1, columnspacing=1.4)

    # ---------------- right: Repo retention ladder + cutoff ledger
    led = DIAGNOSTICS["repo_ledger"]
    order = [("v2b", "v2b (reference)"), ("wise_070", "λ-weighted 0.70"), ("deep_focus", "deep_focus"),
             ("v6_sft", "v6-SFT"), ("stock", "Stock")]
    names = [o[1] for o in order]
    solved = [led[o[0]][0] for o in order]
    pcts = [v / 50 * 100 for v in solved]
    cut = [led[o[0]][1] for o in order]
    ypos = np.arange(len(names))[::-1]

    colours = [C_MERGED, C_AMBER, C_AMBER, C_ROSE, C_STOCK]
    axR.barh(ypos, pcts, height=0.52, color=colours, zorder=3)
    for y0, sv, p_, c_ in zip(ypos, solved, pcts, cut):
        axR.text(p_ + 1.6, y0, f"{sv}/50  ·  {p_:.0f}%", va="center", ha="left",
                 fontsize=8.6, family=MONO, color="#1F2937")
        badge = C_GAIN if c_ < 5 else (C_AMBER if c_ < 30 else C_ROSE)
        # short "cut n%" badge: the longer "cutoff n%" string collided with the
        # "n/50 · p%" label on the 12% bars at 300 DPI.
        axR.text(1.6, y0, f"cut {c_:.0f}%", va="center", ha="left", fontsize=7.2,
                 family=MONO, color="white", alpha=0.95,
                 bbox=dict(boxstyle="round,pad=0.24,rounding_size=0.4", facecolor=badge, edgecolor="none"))

    axR.set_yticks(ypos); axR.set_yticklabels(names, fontsize=9.2, color=INK)
    axR.set_xlim(0, 100); axR.set_ylim(-0.7, len(names) - 0.3)
    axR.set_xticks(range(0, 101, 20)); axR.set_xticklabels([f"{t}%" for t in range(0, 101, 20)], fontsize=8.6)
    axR.grid(axis="x", color=GRID, linestyle=(0, (3, 4)), linewidth=0.8, zorder=1)
    axR.set_axisbelow(True)
    axR.set_xlabel("Repo /50 solved (%)", fontsize=9)
    title(axR, "Damping & CoT-drop ledger",
          "shallow weight edits on Δ_total lose the held-out task")

    frame(fig)
    footnote(fig,
             "Left: v2b-merged blocks v7-stage1:outputs/freeze-audit/v2b_integrity.json; v2b-repro "
             "outputs/v2b-final-rtx/merge_integrity.json.\n"
             "Truncation floor runs/merge_forensics.json (1.7452/1.7454); v8-SMPO RNE 0.1172 runs/FREEZE2_AUDIT.md.\n"
             "Right: λ-weighted 0.70 and deep_focus v7-stage1:outputs/v2b-weight-sweep/*/repo.json; v6-SFT "
             "phase1/V6_SFT_RESULT.md; v2b and Stock 20261203-deep. One pass per arm (seed 37).")
    fig.subplots_adjust(left=0.105, right=0.985, top=0.845, bottom=0.235)
    p = Path(outdir) / "engineering_diagnostics.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.25, facecolor=CANVAS)
    _report_bbox(fig, p.name)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- chart 3
def chart_multichallenge(scores, outdir):
    s = scores["suites"]["multichallenge_266"]
    a = DIAGNOSTICS["mc_audit"]
    names = ["Stock", "v2b-merged", "v10-RFT-WC"]
    u, st, cut = a["unguarded"], a["strict"], a["cutoff"]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14, 5.4),
                                   gridspec_kw={"width_ratios": [1.0, 1.12], "wspace": 0.28})
    fig.patch.set_facecolor(CANVAS)
    panel(axL); panel(axR)

    x = np.arange(len(names)); w = 0.34
    axL.bar(x - w / 2, u, w, color=C_STOCK, zorder=3, label="unguarded (empty = pass)")
    axL.bar(x + w / 2, st, w, color=C_MERGED, zorder=3, label="strict (empty = fail)")
    for xi, uv, sv in zip(x, u, st):
        axL.text(xi - w / 2, uv + 0.9, f"{uv:.1f}", ha="center", va="bottom", fontsize=8.4, family=MONO)
        axL.text(xi + w / 2, sv + 0.9, f"{sv:.1f}", ha="center", va="bottom", fontsize=8.4, family=MONO)
        axL.annotate("", xy=(xi + w / 2, sv - 0.4), xytext=(xi - w / 2, uv - 0.4),
                     arrowprops=dict(arrowstyle="-|>", color=C_ROSE, lw=1.3,
                                     connectionstyle="arc3,rad=-0.18"), zorder=5)

    for xi, c_ in zip(x, cut):
        axL.text(xi, 3.0, f"cutoff {c_:.1f}%", ha="center", va="bottom", fontsize=7.8,
                 family=MONO, color="white",
                 bbox=dict(boxstyle="round,pad=0.3,rounding_size=0.4", facecolor=C_AMBER,
                           edgecolor="none"))

    axL.set_xticks(x); axL.set_xticklabels(names, fontsize=9.4, color=INK)
    axL.set_ylim(0, 100); axL.set_yticks(range(0, 101, 20))
    axL.set_yticklabels([f"{t}%" for t in range(0, 101, 20)], fontsize=8.6)
    axL.grid(axis="y", color=GRID, linestyle=(0, (3, 4)), linewidth=0.8, zorder=1)
    axL.set_axisbelow(True)
    axL.set_ylabel("MultiChallenge /266 pass (%)", fontsize=9)
    title(axL, "Empty-response grader bug inflates every baseline",
          "same judge, prompt and parser — only the empty-response guard differs")
    axL.legend(loc="upper right", frameon=False, fontsize=8.4, handlelength=1.1)

    # ---------------- right: sub-axes Stock vs repro
    axes_order = [("INFERENCE_MEMORY", "IM"), ("INSTRUCTION_RETENTION", "IR"),
                  ("RELIABLE_VERSION_EDITING", "RVE"), ("SELF_COHERENCE", "SC")]
    stock_axes = {"INFERENCE_MEMORY": 51.38, "INSTRUCTION_RETENTION": 62.32,
                  "RELIABLE_VERSION_EDITING": 55.00, "SELF_COHERENCE": 56.25}
    repro_axes = {k: float(v["pct"]) for k, v in s["v2b_repro"]["axes"].items()}
    labels = [lbl for _, lbl in axes_order]
    sv = [stock_axes[k] for k, _ in axes_order]
    rv = [repro_axes[k] for k, _ in axes_order]

    xx = np.arange(len(labels))
    axR.bar(xx - w / 2, sv, w, color=C_STOCK, zorder=3, label="Stock (RTX)")
    axR.bar(xx + w / 2, rv, w, color=C_REPRO, zorder=3, label="v2b-repro (RTX)")
    for xi, a0, b0 in zip(xx, sv, rv):
        axR.text(xi - w / 2, a0 + 0.9, f"{a0:.1f}", ha="center", va="bottom", fontsize=8.2, family=MONO)
        axR.text(xi + w / 2, b0 + 0.9, f"{b0:.1f}", ha="center", va="bottom", fontsize=8.2, family=MONO)
        d = b0 - a0
        axR.text(xi, min(a0, b0) - 4.6, f"{'+' if d >= 0 else '−'}{abs(d):.1f}", ha="center",
                 va="top", fontsize=8.0, family=MONO, color=C_GAIN if d >= 0 else C_ROSE)

    axR.set_xticks(xx); axR.set_xticklabels(labels, fontsize=9.4, color=INK)
    axR.set_ylim(0, 100); axR.set_yticks(range(0, 101, 20))
    axR.set_yticklabels([f"{t}%" for t in range(0, 101, 20)], fontsize=8.6)
    axR.grid(axis="y", color=GRID, linestyle=(0, (3, 4)), linewidth=0.8, zorder=1)
    axR.set_axisbelow(True)
    axR.set_ylabel("axis pass (%)", fontsize=9)
    axR.set_xlabel("MultiChallenge sub-axis", fontsize=9)
    title(axR, "Where the strict score goes: sub-axis breakdown",
          "IM inference-memory · IR instruction-retention · RVE version-editing · SC coherence")
    axR.legend(loc="upper right", frameon=False, fontsize=8.4, handlelength=1.1)

    frame(fig)
    footnote(fig,
             "Grade audit: runs/V10_MC_GRADER_AUDIT.md.  v10 unguarded 47.37% and strict 40.60% from "
             "outputs/v10-rft-wc/mc_v10_stockgrader_summary.json and mc_v10_summary.json.\n"
             "Strict empty-as-fail: Stock 148/266, v2b 123/254, v10 108/266.  Cutoff badges are "
             "length-truncated generations (Stock 22/266, v2b 39/254, v10 41/266).\n"
             "Sub-axis denominators: IM 109, IR 69, RVE 40, SC 48; the v2b sub-axes are the RTX reproduction.")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.845, bottom=0.235)
    p = Path(outdir) / "multichallenge_audit.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.25, facecolor=CANVAS)
    _report_bbox(fig, p.name)
    plt.close(fig)
    return p


def check_text_bboxes(fig):
    """Programmatic text-bbox overlap/clipping check. Returns a list of problem strings
    (empty = zero collisions). Checks every Text artist's window extent stays inside the
    figure canvas and that no two text artists overlap."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bb = fig.bbox
    problems = []
    texts = [t for ax in fig.axes for t in ax.texts]
    texts += list(fig.texts)
    texts = [t for t in texts if t.get_text().strip()]

    # 1) clipping: every text bbox must fit inside the figure canvas
    for t in texts:
        tb = t.get_window_extent(renderer)
        if tb.width == 0 or tb.height == 0:
            continue
        if not (fig_bb.contains(tb.x0, tb.y0) and fig_bb.contains(tb.x1, tb.y1)):
            problems.append(f"clipped: {t.get_text()!r} bbox=({tb.x0:.0f},{tb.y0:.0f},{tb.x1:.0f},{tb.y1:.0f})")

    # 2) pairwise overlap among text artists
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in texts]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            s0, b0 = boxes[i]
            s1, b1 = boxes[j]
            if b0.width == 0 or b0.height == 0 or b1.width == 0 or b1.height == 0:
                continue
            if b0.overlaps(b1):
                problems.append(f"overlap: {s0!r} <-> {s1!r}")
    return problems


BBOX_PROBLEMS = []


def _report_bbox(fig, name):
    """Run the text-bbox overlap/clipping check at the shipped 300 DPI, print a verdict,
    and record failures."""
    fig.set_dpi(300)
    problems = check_text_bboxes(fig)
    if problems:
        print(f"[bbox] {name}: {len(problems)} collision(s)")
        for pr in problems:
            print("        " + pr)
        BBOX_PROBLEMS.extend(f"{name}: {pr}" for pr in problems)
    else:
        print(f"[bbox] {name}: OK (zero text collisions)")


def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent.parent            # competition/
    ap.add_argument("--scores", default=str(here / "inkling2/runs/final_package/CANONICAL_SCORES.json"))
    ap.add_argument("--out", default=str(here / "assets"))
    args = ap.parse_args()

    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    scores, _ = load_scores(args.scores)
    for p in (chart_hero(scores, outdir), chart_engineering(outdir), chart_multichallenge(scores, outdir)):
        print("wrote", p)
    if BBOX_PROBLEMS:
        raise SystemExit(f"BBOX_CHECK_FAILED: {len(BBOX_PROBLEMS)} text collision(s)/clipping")
    print("BBOX_CHECK_PASS")


if __name__ == "__main__":
    main()
