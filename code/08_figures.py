#!/usr/bin/env python3
"""Draw the result figures of the paper from the result tables (600 dpi PNG + vector PDF).

By default the labels are in English and the files are written to results/figures/en/ with sans-serif fonts
and lines of at least 1 pt. With `--zh` the labels are in Chinese, the figure style follows the graphics rules of
the Chinese journal that the Chinese manuscript is prepared for (6.5 pt Fangsong text, 0.5 pt lines, 6.7 cm for a
single-column figure and 14 cm for a full-width figure) and the files are written to results/figures/:
fig2_main, fig3_calib, fig4_recovery, fig5_scaling, fig6_budget (.png for Word, .pdf for LaTeX).
The journal prints in black and white; the default colours differ clearly in lightness (dark blue, teal and orange
for dark, middle and light grey), and COLOR=False gives an all-grey version.
Fig. 1 (framework) is drawn by 08b_fig_framework.py.
Usage: python3 08_figures.py [--zh]
"""
import csv
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
TAB = Path(os.environ.get("LPDP_TABLES") or RES / "tables")
PROC = Path(os.environ.get("LPDP_PROC") or ROOT / "data/processed")
ZH = "--zh" in sys.argv
FIG = RES / "figures" if ZH else RES / "figures" / "en"
FIG.mkdir(parents=True, exist_ok=True)

COLOR = True                              # False = all grey (the journal prefers no colour)
FS = 6.5 if ZH else 7.0                   # 6.5 pt for the Chinese journal; 7 pt for the English figures
LW = 0.5 if ZH else 1.0                   # Chinese journal: 0.5 pt lines; English figures: no line below 1 pt
if ZH:
    FONT = "/root/.fonts/ZhuqueFangsong-Regular.ttf"     # Fangsong font file of the Chinese manuscript
    if Path(FONT).exists():
        font_manager.fontManager.addfont(FONT)
        FAMILY = font_manager.FontProperties(fname=FONT).get_name()
    else:
        FAMILY = "sans-serif"
else:
    FAMILY = "sans-serif"
plt.rcParams.update({
    "font.family": FAMILY,
    "font.size": FS,
    "axes.unicode_minus": False,           # ASCII minus sign: the Fangsong font lacks the mathematical minus
    "mathtext.default": "regular",         # no math font switch inside the figures
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "axes.linewidth": LW * 1.2,
    "xtick.major.width": LW,
    "ytick.major.width": LW,
    "xtick.minor.width": LW,
    "ytick.minor.width": LW,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "xtick.labelsize": FS,
    "ytick.labelsize": FS,
    "axes.labelsize": FS,
    "axes.labelpad": 2.0,
    "legend.fontsize": FS,
    "legend.frameon": False,
    "legend.handlelength": 1.2,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.2,
    "legend.borderaxespad": 0.2,
})

CM = 1 / 2.54
W1 = 6.7                                  # width of a single-column figure / cm
WW = 14.0                                 # width of a full-width figure / cm

if COLOR:
    # Colour-blind friendly and clearly different in lightness: dark blue L*~40, teal ~58, orange ~76.
    C_LPDP, C_RAW, C_RAND, C_GRAY = "#0B5FA5", "#009E73", "#F2B134", "#8C8C8C"
else:
    C_LPDP, C_RAW, C_RAND, C_GRAY = "#1A1A1A", "#6E6E6E", "#B0B0B0", "#8C8C8C"
EDGE = "#333333"
BAR_EDGE = 0.4 if ZH else 1.0             # bar outlines follow the minimum line width of each journal
LINE = 0.8 if ZH else 1.0

GRAPHS = ["edu_dm", "edu_geo", "edu_phy", "edu_pre", "edu_course",
          "edu_course_tc", "onet_job", "onet_job35", "esco_job"]
GLABELS = ["EduDM", "EduGeo", "EduPhy", "EduPre", "EduCourse",
           "EduCourseTC", "OnetJob", "OnetJob35", "EscoJob"]

# Labels of the two languages; the Chinese labels are the ones of the Chinese manuscript.
TEXT = {
    "rel_R": ("Mean path reliability R", "平均路径可靠比 R"),
    "rel_r": ("Path reliability R", "路径可靠比 R"),
    "hit": ("Hit rate of completed edges", "补全边命中率"),
    "hit_short": ("Hit rate", "命中率"),
    "raw": ("LPDP-uncalibrated", "LPDP-原始"),
    "rand": ("LPDP, random selection (100 seeds)", "LPDP-随机选边（100个种子）"),
    "val": ("Empirical hit rate on the validation set (calibrated confidence)", "验证集经验命中率（校准置信度）"),
    "test": ("Realized hit rate on the test set", "测试集实际命中率"),
    "rank": ("Candidate rank k", "候选排名 k"),
    "before": ("Before recovery (NoRec)", "恢复前（NoRec）"),
    "after": ("LPDP after recovery", "LPDP恢复后"),
    "full": ("Full replanning", "全量重规划"),
    "inc": ("Incremental replanning", "增量重规划"),
    "size": ("Size n (nodes of the synthetic DAG)", "规模 n（合成DAG节点数）"),
    "time": ("Replanning time/ms", "重规划耗时/ms"),
    "times": ("{:.1f}x", "{:.1f} 倍"),
    "pred": ("Expected gain", "预期增益"),
    "real": ("Realized gain", "实际增益"),
    "share": ("Instances with a positive expected gain/%", "预期增益为正的实例占比/%"),
    "gain": ("Selection gain/percentage points", "选边增益/百分点"),
}


def tr(key):
    return TEXT[key][int(ZH)]


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", FIG / f"{stem}.png")


def style_bars(ax, rot=35):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", linestyle=":", linewidth=0.4 if ZH else 0.6, color="#999999")
    ax.set_axisbelow(True)
    for t in ax.get_xticklabels():
        t.set_rotation(rot)
        t.set_ha("right")
        t.set_rotation_mode("anchor")


def plain_log(axis, unit=""):
    """Label a logarithmic axis with plain numbers (0.01, 0.1, 1, 10, ...) instead of a math font."""
    def f(v, _):
        return f"{v:g}" + unit
    axis.set_major_formatter(ticker.FuncFormatter(f))
    axis.set_minor_formatter(ticker.NullFormatter())


def panel(ax, letter, title=None):
    """Panel label: lower-case bold letter, optionally followed by a title (English figures)."""
    label = letter if ZH or not title else f"{letter}  {title}"
    if title and ZH:
        label = f"({letter}) {title}"
    ax.set_title(label, fontsize=FS, pad=2, fontweight="normal" if ZH else "bold")


def _load(name):
    with open(TAB / name) as f:
        return list(csv.DictReader(f))


# ---------- Fig. 2 main comparison (full width): random selection is the mean over 100 seeds, error bars = s.d. ----------
def fig_main():
    main = {(r["graph"], r["method"]): r for r in _load("main_comparison.csv") if r["K"] == "3"}
    rnd = {r["graph"]: r for r in _load("random_seeds_summary.csv")}
    methods = [("LPDP", "LPDP", C_LPDP, None),
               ("LPDP-uncalibrated", tr("raw"), C_RAW, None),
               ("Random", tr("rand"), C_RAND, "std")]
    fig, axes = plt.subplots(1, 2, figsize=(WW * CM, 5.6 * CM))
    fig.subplots_adjust(wspace=0.24, left=0.06, right=0.995, bottom=0.2, top=0.86)
    x = list(range(len(GRAPHS)))
    w = 0.26
    for ax, letter, key, ylab, ylim, rkey, skey in (
            (axes[0], "a", "avg_R", tr("rel_R"), (0.5, 1.05), "R_rand_mean", "R_rand_std"),
            (axes[1], "b", "avg_cmpR", tr("hit"), (0, 0.8), "hit_rand_mean", "hit_rand_std")):
        for i, (m, lab, col, err) in enumerate(methods):
            xs = [xi + (i - 1) * w for xi in x]
            if err:
                vals = [float(rnd[g][rkey]) for g in GRAPHS]
                errs = [float(rnd[g][skey]) for g in GRAPHS]
                ax.bar(xs, vals, w * 0.92, label=lab, color=col, edgecolor=EDGE, linewidth=BAR_EDGE,
                       yerr=errs, capsize=1.6, error_kw={"elinewidth": LINE, "capthick": LINE, "ecolor": EDGE})
            else:
                vals = [float(main[(g, m)][key]) if main[(g, m)][key] else 0.0 for g in GRAPHS]
                ax.bar(xs, vals, w * 0.92, label=lab, color=col, edgecolor=EDGE, linewidth=BAR_EDGE)
        ax.set_xticks(x)
        ax.set_xticklabels(GLABELS)
        style_bars(ax, rot=35)
        ax.set_ylabel(ylab)
        ax.set_ylim(*ylim)
        ax.tick_params(axis="x", pad=1.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.045))
    save(fig, "fig2_main")


# ---------- Fig. 3 rank-bucket calibration (full width, three graphs) ----------
def fig_calib():
    graphs = [("onet_job", "OnetJob"), ("edu_course_tc", "EduCourseTC"), ("esco_job", "EscoJob")]
    topk = 5
    fig, axes = plt.subplots(1, 3, figsize=(WW * CM, 4.9 * CM))
    fig.subplots_adjust(wspace=0.22, left=0.06, right=0.995, bottom=0.19, top=0.80)
    x = list(range(1, topk + 1))
    w = 0.36
    for pi, (ax, (name, glabel)) in enumerate(zip(axes, graphs)):
        with open(PROC / f"preds/{name}.json") as f:
            preds = json.load(f)
        vhit, vcnt, thit, tcnt = [0] * topk, [0] * topk, [0] * topk, [0] * topk
        for q in preds["queries"]:
            for k, c in enumerate(q["cands"][:topk]):
                if q["split"] == "valid":
                    vcnt[k] += 1
                    vhit[k] += c["hit"]
                else:
                    tcnt[k] += 1
                    thit[k] += c["hit"]
        ax.bar([xi - w / 2 for xi in x], [vhit[k] / vcnt[k] for k in range(topk)], w, color=C_LPDP,
               edgecolor=EDGE, linewidth=BAR_EDGE, label=tr("val"))
        ax.bar([xi + w / 2 for xi in x], [thit[k] / tcnt[k] for k in range(topk)], w, color=C_RAND,
               edgecolor=EDGE, linewidth=BAR_EDGE, label=tr("test"))
        ax.set_xticks(x)
        ax.set_xlabel(tr("rank"))
        ax.set_ylim(0, 1.0)
        panel(ax, "abc"[pi], glabel)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", linestyle=":", linewidth=0.4 if ZH else 0.6, color="#999999")
        ax.set_axisbelow(True)
        if pi == 0:
            ax.set_ylabel(tr("hit_short"))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.05))
    save(fig, "fig3_calib")


# ---------- Fig. 4 failure recovery (single column): reliability before and after recovery on the nine graphs ----------
def fig_recovery():
    rows = {(r["graph"], int(r["K"]), r["method"]): r for r in _load("recovery.csv")}
    order = GRAPHS
    labels = GLABELS
    fig, ax = plt.subplots(figsize=(W1 * CM, 6.0 * CM))
    fig.subplots_adjust(left=0.33, right=0.97, bottom=0.2, top=0.84)
    for gi, g in enumerate(order):
        lp, no = rows[(g, 3, "LPDP")], rows[(g, 3, "NoRec")]
        r0, r1 = float(lp["initial_R"]), float(lp["final_R"])
        ax.plot([r0, r1], [gi, gi], color="#555555", linewidth=LINE, zorder=1)
        ax.plot([r0], [gi], "o", markersize=3.2, markerfacecolor="white", markeredgecolor=C_GRAY,
                markeredgewidth=LINE, linestyle="none", label=tr("before") if gi == 0 else None, zorder=2)
        ax.plot([r1], [gi], "o", markersize=3.2, color=C_LPDP, linestyle="none",
                label=tr("after") if gi == 0 else None, zorder=3)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0.6, 1.04)
    ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel(tr("rel_r"))
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="x", linestyle=":", linewidth=0.4 if ZH else 0.6, color="#999999")
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", ncol=2, bbox_to_anchor=(-0.36, 1.0), borderaxespad=0.1)
    save(fig, "fig4_recovery")


# ---------- Fig. 5 time of incremental and full replanning versus the plan size (single column) ----------
def fig_scaling():
    rows = _load("scaling.csv")
    n = [int(r["n"]) for r in rows]
    ti = [float(r["time_inc_ms"]) for r in rows]
    tf = [float(r["time_full_ms"]) for r in rows]
    ratio = [b / a for a, b in zip(ti, tf)]
    fig, ax = plt.subplots(figsize=(W1 * CM, 5.0 * CM))
    fig.subplots_adjust(left=0.17, right=0.96, bottom=0.2, top=0.97)
    ax.plot(n, tf, "s--", color=C_RAND, markerfacecolor="white", markersize=3.2, linewidth=LINE,
            label=tr("full"))
    ax.plot(n, ti, "o-", color=C_LPDP, markersize=3.2, linewidth=LINE, label=tr("inc"))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(n)
    ax.set_xticklabels([str(v) for v in n])
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    plain_log(ax.yaxis)
    ax.set_xlabel(tr("size"))
    ax.set_ylabel(tr("time"))
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(True, linestyle=":", linewidth=0.4 if ZH else 0.6, color="#999999")
    ax.set_axisbelow(True)
    # speed-up at each size (computed from the data), annotated above the two curves
    ylo, yhi = min(ti + tf), max(ti + tf)
    ax.set_ylim(ylo / 1.9, yhi * 2.6)
    for k, (xi, b, r_) in enumerate(zip(n, tf, ratio)):
        ax.annotate(tr("times").format(r_), xy=(xi, b), xytext=(5, 3) if k == 0 else (0, 4), textcoords="offset points",
                    ha="left" if k == 0 else "center", va="bottom", color="#333333",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.0))
    save(fig, "fig5_scaling")


# ---------- Fig. 6 effect of the risk budget on the selection gain (single column); data: summary of 13_selection_gain.py ----------
def fig_budget():
    """B = 4, 2, 1. Left: share of instances with a positive expected gain (more acyclic candidates than the budget,
    and calibrated confidences that are not all equal); right: on these instances, the gain of LPDP over the mean of
    100 random-selection runs, expected (estimated from the calibrated confidences at planning time) and realized."""
    def summ(sub):
        with open(TAB / sub / "selection_gain_summary.csv") as f:
            return {r["scope"]: r for r in csv.DictReader(f)}
    S = [summ(Path(".")), summ(Path("budget_B2")), summ(Path("budget_B1"))]       # B = 4, 2, 1
    share = [100 * int(s_["effective"]["n"]) / int(s_["all"]["n"]) for s_ in S]
    pred = [100 * float(s_["effective"]["g_pred_mean"]) for s_ in S]
    real = [100 * float(s_["effective"]["g_real_mean"]) for s_ in S]
    fig, axes = plt.subplots(1, 2, figsize=(W1 * CM, 4.9 * CM), gridspec_kw={"width_ratios": [1, 1.45]})
    fig.subplots_adjust(wspace=0.6, left=0.125, right=0.995, bottom=0.165, top=0.84)
    x = list(range(3))
    labels = [f"B={b_}" for b_ in (4, 2, 1)]
    top = dict(xytext=(0, 1.2), textcoords="offset points", ha="center", va="bottom")

    def frame(ax):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", linestyle=":", linewidth=0.4 if ZH else 0.6, color="#999999")
        ax.set_axisbelow(True)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.tick_params(axis="x", pad=1.5)
        ax.tick_params(axis="y", length=2)

    ax = axes[0]
    ax.bar(x, share, 0.6, color=C_RAW, edgecolor=EDGE, linewidth=BAR_EDGE)
    for xi, v in zip(x, share):
        ax.annotate(f"{v:.0f}%", (xi, v), **top)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel(tr("share"))
    frame(ax)

    ax = axes[1]
    w = 0.36
    ax.bar([xi - w / 2 for xi in x], pred, w * 0.94, color="#FBE7B3" if COLOR else "#E3E3E3", edgecolor=C_RAND,
           linewidth=LINE, label=tr("pred"))
    ax.bar([xi + w / 2 for xi in x], real, w * 0.94, color=C_LPDP, edgecolor=EDGE, linewidth=BAR_EDGE, label=tr("real"))
    for xi, a_, c_ in zip(x, pred, real):
        ax.annotate(f"{a_:.1f}", (xi - w / 2, a_), **top)
        ax.annotate(f"{c_:.1f}", (xi + w / 2, c_), **top)
    ax.set_ylim(0, 15.5)
    ax.set_yticks([0, 5, 10])
    ax.set_ylabel(tr("gain"))
    fig.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.015))
    frame(ax)
    save(fig, "fig6_budget")


# ======================= Data figures of the English manuscript =======================
# Drawn to the figure guidelines of the English journal (sans-serif lettering of one size, white background, no line
# thinner than 1 pt, lower-case bold panel letters, lower-case labels with a capital first letter). Every figure is
# rendered at the width at which it is printed in the manuscript (text width 131 mm), so the 7 pt lettering keeps
# its final size. Vector PDF for the submission and a 600 dpi PNG for slides; the framework figure is drawn by hand.
# Usage: python3 08_figures.py --sr DIR     -> DIR/fig2-calibration, fig3-scaling, fig4-budget (.pdf, .png)

MM = 1 / 25.4
W_FULL, W_HALF = 131 * MM, 92 * MM          # printed with \\textwidth and with 0.7\\textwidth
SR_FONTS = ["TeX Gyre Heros", "Nimbus Sans", "DejaVu Sans"]   # Helvetica and its clones (first available)


def sr_style():
    plt.rcParams.update({
        "font.family": SR_FONTS, "font.size": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 1.0,
        "xtick.major.width": 1.0, "ytick.major.width": 1.0, "xtick.minor.width": 1.0, "ytick.minor.width": 1.0,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.pad": 2, "ytick.major.pad": 2,
        "axes.labelpad": 2.5, "legend.frameon": False, "legend.handlelength": 1.5, "legend.handletextpad": 0.6,
        "legend.columnspacing": 1.6, "legend.borderaxespad": 0.2, "axes.unicode_minus": False,
        "mathtext.default": "regular", "pdf.fonttype": 42,
    })


def sr_save(fig, out, stem):
    (out / "png-600dpi").mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.pdf")
    fig.savefig(out / "png-600dpi" / f"{stem}.png", dpi=600)
    plt.close(fig)
    print("saved", out / f"{stem}.pdf")


def sr_letter(ax, letter):
    """Lower-case bold panel letter above the top-left corner of the panel."""
    ax.text(0.0, 1.03, letter, transform=ax.transAxes, fontsize=7, fontweight="bold", ha="left", va="bottom")


def sr_title(ax, text):
    ax.text(0.5, 1.03, text, transform=ax.transAxes, fontsize=7, ha="center", va="bottom")


def sr_calibration(out):
    """Fig. 2: rank-bucket calibration on three graphs; bars = calibrated confidence and observed test hit rate."""
    graphs = [("onet_job", "OnetJob"), ("edu_course_tc", "EduCourseTC"), ("esco_job", "EscoJob")]
    rows = {r["graph"]: r for r in _load("calibration.csv")}
    fig, axes = plt.subplots(1, 3, figsize=(W_FULL, 47 * MM))
    fig.subplots_adjust(wspace=0.30, left=0.075, right=0.995, bottom=0.17, top=0.78)
    x = list(range(1, 6))
    w = 0.38
    for ax, letter, (name, glabel) in zip(axes, "abc", graphs):
        r = rows[name]
        p = [float(r[f"p_calib_{k}"]) for k in x]
        t = [float(r[f"test_hit_{k}"]) for k in x]
        ax.bar([xi - w / 2 for xi in x], p, w, color=C_LPDP, edgecolor=EDGE, linewidth=1.0,
               label="Calibrated confidence (validation set)")
        ax.bar([xi + w / 2 for xi in x], t, w, color=C_RAND, edgecolor=EDGE, linewidth=1.0,
               label="Observed hit rate (test set)")
        ax.set_xticks(x)
        ax.set_xlabel("Candidate rank $k$")
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0, 0.5, 1.0])
        sr_title(ax, glabel)
        sr_letter(ax, letter)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Hit rate")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    sr_save(fig, out, "fig2-calibration")


def sr_scaling(out):
    """Fig. 3: running time of incremental and full replanning versus the plan size (log--log)."""
    rows = _load("scaling.csv")
    n = [int(r["n"]) for r in rows]
    ti = [float(r["time_inc_ms"]) for r in rows]
    tf = [float(r["time_full_ms"]) for r in rows]
    fig, ax = plt.subplots(figsize=(W_HALF, 58 * MM))
    fig.subplots_adjust(left=0.165, right=0.97, bottom=0.185, top=0.97)
    ax.plot(n, tf, "s--", color=C_RAND, markerfacecolor="white", markeredgewidth=1.0, markersize=3.6,
            linewidth=1.0, label="Full replanning")
    ax.plot(n, ti, "o-", color=C_LPDP, markersize=3.6, linewidth=1.0, label="Incremental replanning")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(n)
    ax.set_xticklabels(["100", "200", "500", "1,000", "2,000"])
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    yticks = [0.5, 1, 2, 5, 10, 20]
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{v:g}" for v in yticks])
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    ax.set_ylim(0.3, 50)
    ax.set_xlabel("Plan size (number of nodes)")
    ax.set_ylabel("Replanning time (ms)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for xi, a, b in zip(n, ti, tf):
        ax.annotate(f"{b / a:.1f}\u00d7", xy=(xi, b), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", color="#333333")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.0))
    sr_save(fig, out, "fig3-scaling")


def sr_budget(out):
    """Fig. 4: (a) share of instances with a positive expected gain, (b) expected and realized selection gain, for
    B = 4, 2, 1; data from the summary tables of 13_selection_gain.py."""
    def summ(sub):
        with open(TAB / sub / "selection_gain_summary.csv") as f:
            return {r["scope"]: r for r in csv.DictReader(f)}
    S = [summ(Path(".")), summ(Path("budget_B2")), summ(Path("budget_B1"))]       # B = 4, 2, 1
    share = [100 * int(s_["effective"]["n"]) / int(s_["all"]["n"]) for s_ in S]
    pred = [100 * float(s_["effective"]["g_pred_mean"]) for s_ in S]
    real = [100 * float(s_["effective"]["g_real_mean"]) for s_ in S]
    fig, axes = plt.subplots(1, 2, figsize=(W_FULL, 58 * MM), gridspec_kw={"width_ratios": [1, 1.45]})
    fig.subplots_adjust(wspace=0.45, left=0.105, right=0.99, bottom=0.15, top=0.80)
    x = list(range(3))
    top = dict(xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7)

    def frame(ax):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_xticks(x)
        ax.set_xticklabels(["$B$ = 4", "$B$ = 2", "$B$ = 1"])

    ax = axes[0]
    ax.bar(x, share, 0.6, color=C_RAW, edgecolor=EDGE, linewidth=1.0)
    for xi, v in zip(x, share):
        ax.annotate(f"{v:.0f}%", (xi, v), **top)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("Instances with positive\nexpected gain (%)")
    sr_letter(ax, "a")
    frame(ax)

    ax = axes[1]
    w = 0.36
    ax.bar([xi - w / 2 for xi in x], pred, w * 0.94, color="#FBE7B3" if COLOR else "#E3E3E3", edgecolor=C_RAND,
           linewidth=1.0, label="Expected gain")
    ax.bar([xi + w / 2 for xi in x], real, w * 0.94, color=C_LPDP, edgecolor=EDGE, linewidth=1.0,
           label="Realized gain")
    for xi, a_, c_ in zip(x, pred, real):
        ax.annotate(f"{a_:.1f}", (xi - w / 2, a_), **top)
        ax.annotate(f"{c_:.1f}", (xi + w / 2, c_), **top)
    ax.set_ylim(0, max(pred + real) * 1.3)
    ax.set_yticks([0, 5, 10, 15])
    ax.set_ylabel("Selection gain (percentage points)")
    sr_letter(ax, "b")
    frame(ax)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.72, 1.0))
    sr_save(fig, out, "fig4-budget")


if __name__ == "__main__":
    if "--sr" in sys.argv:
        out = Path(sys.argv[sys.argv.index("--sr") + 1])
        out.mkdir(parents=True, exist_ok=True)
        sr_style()
        sr_calibration(out)
        sr_scaling(out)
        sr_budget(out)
    else:
        fig_main()
        fig_calib()
        fig_recovery()
        fig_scaling()
        fig_budget()
        print("figures done (COLOR=%s, lang=%s, dir=%s)" % (COLOR, "zh" if ZH else "en", FIG))
