#!/usr/bin/env python3
"""
Figures for the report, built only from the report.json files in results/ (no training, no data).

  val_curves      validation AbsRel during training, one panel per label budget
  epochs          validation AbsRel against passes over the labeled images (63k-step runs)
  hyperparams     validation AbsRel at 1% labels against the teacher weight, edge weight and learning rate
  test_budget     test AbsRel against the label budget
  test_checks_1   test AbsRel at 1% labels, E1 and E4 under each check
  test_errors     where the teacher helps: scale-aligned AbsRel by budget, AbsRel by distance at 1%

Run from the repository root:
  python scripts/make_figures.py --out figures
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
BUDGETS = {462: "1%", 2312: "5%", 11562: "25%", 46248: "100%"}

# fixed series order and colors (categorical slots 1-4, validated for color-vision deficiency)
SERIES = {
    "E1": {"label": "E1 labels only", "color": "#2a78d6", "marker": "o"},
    "E4": {"label": "E4 + teacher", "color": "#eb6834", "marker": "s"},
    "decay": {"label": "E4 + teacher decay", "color": "#1baf7a", "marker": "^"},
    "gtmask": {"label": "E4 + decay + GT mask", "color": "#eda100", "marker": "D"},
}
INK, INK2, GRID = "#1f1f1e", "#5f5e5a", "#e6e5e0"

# which run folders hold each (series, budget); several folders = seeds of the same setting
VAL_RUNS = {
    ("E1", 462): [("fix_1_short", "462/gt")],
    ("E4", 462): [("fix_1_short", "462/semi_edge")],
    ("decay", 462): [("decay_1_5_25", "462/semi_edge")],
    ("gtmask", 462): [("gtmask_decay", "462/semi_edge")],
    ("E1", 2312): [("main_5_short", "2312/gt")],
    ("E4", 2312): [("main_5_short", "2312/semi_edge")],
    ("decay", 2312): [("decay_1_5_25", "2312/semi_edge")],
    ("gtmask", 2312): [("gtmask_decay", "2312/semi_edge"), ("gtmask_seeds", "2312/semi_edge")],
    ("E1", 11562): [("budgets_25_100", "11562/gt"), ("e1_25_seeds", "11562/gt")],
    ("E4", 11562): [("budgets_25_100", "11562/semi_edge")],
    ("decay", 11562): [("decay_1_5_25", "11562/semi_edge")],
    ("gtmask", 11562): [("gtmask_decay", "11562/semi_edge"), ("gtmask_seeds", "11562/semi_edge")],
    ("E1", 46248): [("budgets_25_100", "46248/gt")],
    ("E4", 46248): [("budgets_25_100", "46248/semi_edge")],
    ("decay", 46248): [("decay_100", "46248/semi_edge")],
    ("gtmask", 46248): [("gtmask_decay", "46248/semi_edge")],
}
# test groups: (series, budget) -> run folders, matched with recipe and label count
TEST_RUNS = {
    "E1": {462: ["fix_1_short"], 2312: ["main_5_short"], 11562: ["budgets_25_100", "e1_25_seeds"],
           46248: ["budgets_25_100"]},
    "E4": {462: ["fix_1_short"], 2312: ["main_5_short"], 11562: ["budgets_25_100"],
           46248: ["budgets_25_100"]},
    "decay": {462: ["decay_1_5_25"], 2312: ["decay_1_5_25"], 11562: ["decay_1_5_25"], 46248: ["decay_100"]},
    "gtmask": {462: ["gtmask_decay"], 2312: ["gtmask_decay", "gtmask_seeds"],
               11562: ["gtmask_decay", "gtmask_seeds"], 46248: ["gtmask_decay"]},
}
CHECKS_1 = [("Default (3 seeds)", "fix_1_short"), ("Other subset k=1", "subsets_1_k1"),
            ("Other subset k=2", "subsets_1_k2"), ("Augmentation", "reg_1_aug"),
            ("Weight decay 0.01", "reg_1_wd"), ("Dropout 0.2", "reg_1_drop"),
            ("63k steps (3 seeds)", "main_1_5"), ("Student tiny (~1M)", "students_1_tiny"),
            ("Student base (~4M)", "students_1_base")]


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 1.5, "lines.markersize": 4.5, "savefig.bbox": "tight", "figure.dpi": 100,
    })


def histories(folder, key):
    """Validation history of every seed of one setting: list of (steps, AbsRel) arrays."""
    res = json.loads((RESULTS / folder / "report.json").read_text())["results"][key]
    return [(np.array([h["step"] for h in r["history"]]), np.array([h["AbsRel"] for h in r["history"]]))
            for r in res["runs"]]


def seed_curves(parts):
    hs = [h for folder, key in parts for h in histories(folder, key)]
    steps = hs[0][0]
    if any(len(s) != len(steps) or (s != steps).any() for s, _ in hs):
        raise SystemExit(f"seeds of {parts} were evaluated at different steps")
    return steps, np.stack([a for _, a in hs])


def save(fig, out, name):
    for ext in ("png", "pdf"):
        meta = {"CreationDate": None} if ext == "pdf" else {}   # same file on every run
        fig.savefig(out / f"{name}.{ext}", dpi=200, metadata=meta)
    plt.close(fig)
    print(f"  {out / name}.png/.pdf")


def val_curves(out):
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.9))
    for ax, (n, name) in zip(axes, BUDGETS.items()):
        for s, spec in SERIES.items():
            steps, a = seed_curves(VAL_RUNS[(s, n)])
            m = a.mean(0)
            ax.plot(steps / 1000, m, color=spec["color"], marker=spec["marker"], label=spec["label"])
            if len(a) > 1:
                ax.fill_between(steps / 1000, a.min(0), a.max(0), color=spec["color"], alpha=0.15, lw=0)
        ax.set_title(f"{name} labeled ({n:,} images)")
        ax.set_xlabel("training step (k)")
        ax.set_xticks([0, 6, 12, 18, 24])
        ax.axvline(12, color=INK2, lw=0.8, ls=":")
    axes[0].set_ylabel("validation AbsRel ↓")
    axes[0].annotate("decay starts", xy=(12, axes[0].get_ylim()[1]), xytext=(13, axes[0].get_ylim()[1]),
                     va="top", fontsize=7, color=INK2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, out, "val_curves")


def epochs(out):
    """main_1_5: 63k steps, 3 seeds. E1 sees 8 labeled images per step, E4 4 (the rest unlabeled)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.9))
    for ax, n in zip(axes, (462, 2312)):
        for s, per_step in (("E1", 8), ("E4", 4)):
            spec = SERIES[s]
            steps, a = seed_curves([("main_1_5", f"{n}/{'gt' if s == 'E1' else 'semi_edge'}")])
            ep = steps * per_step / n
            ax.plot(ep, a.mean(0), color=spec["color"], marker=spec["marker"], label=spec["label"])
            ax.fill_between(ep, a.min(0), a.max(0), color=spec["color"], alpha=0.15, lw=0)
        ax.set_xscale("log")
        ax.set_title(f"{BUDGETS[n]} labeled ({n:,} images), 63k steps")
        ax.set_xlabel("passes over the labeled images (epochs, log scale)")
    axes[0].set_ylabel("validation AbsRel ↓")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    save(fig, out, "epochs")


def hyperparams(out):
    """1% labels, seed 0, one setting changed at a time. The default values are in fix_1_short."""
    def point(folder, key):
        run = json.loads((RESULTS / folder / "report.json").read_text())["results"][key]["runs"][0]
        return run["best"]["AbsRel"], run["history"][-1]["AbsRel"]

    e1, e4, e3 = "462/gt", "462/semi_edge", "462/semi"
    base = "fix_1_short"
    panels = [
        ("teacher weight $\\lambda_t$", ["0.25", "0.5", "1", "2"], 2,
         {"E4": [("hp_lt_025", e4), ("hp_lt_05", e4), (base, e4), ("hp_lt_2", e4)]}),
        ("edge weight $\\lambda_e$", ["0 (E3)", "0.5", "1"], 1,
         {"E4": [("ablation_1_5", e3), (base, e4), ("hp_le_1", e4)]}),
        ("peak learning rate", ["2e-4", "5e-4", "1e-3"], 1,
         {"E1": [("hp_lr_2e4", e1), (base, e1), ("hp_lr_1e3", e1)],
          "E4": [("hp_lr_2e4", e4), (base, e4), ("hp_lr_1e3", e4)]}),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.7), sharey=True)
    for ax, (name, ticks, default, series) in zip(axes, panels):
        x = np.arange(len(ticks))
        for s, parts in series.items():
            spec = SERIES[s]
            best, final = np.array([point(*p) for p in parts]).T
            ax.plot(x, best, color=spec["color"], marker=spec["marker"], label=f"{spec['label']}, best")
            ax.plot(x, final, color=spec["color"], marker=spec["marker"], ls=":", mfc="white",
                    label=f"{spec['label']}, final")
        if "E1" not in series:
            ax.axhline(point(base, e1)[0], color=SERIES["E1"]["color"], lw=1, ls="--")
        ax.set_xticks(x, [f"{t}\n(default)" if i == default else t for i, t in enumerate(ticks)])
        ax.set_xlim(-0.3, len(ticks) - 0.7)
        ax.set_xlabel(name)
    axes[0].set_ylabel("validation AbsRel ↓")
    axes[0].text(3.2, point(base, e1)[0] + 0.001, "E1, default", ha="right", fontsize=7.5, color=INK2)
    handles, labels = axes[2].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    save(fig, out, "hyperparams")


def test_runs():
    runs = []
    for name in ("test_final", "test_seeds"):
        runs += json.loads((RESULTS / name / "report.json").read_text())["runs"]
    for r in runs:
        r.setdefault("group", Path(r["file"]).parent.name)
    return runs


def test_values(runs, groups, n, recipe, student="small", view="raw"):
    v = [r["metrics"][view]["AbsRel"] for r in runs if r["group"] in groups and r["n_lab"] == n
         and r["recipe"] == recipe and r["model"] == "best" and r["student"] == student]
    if not v:
        raise SystemExit(f"no test result for {groups} {n} {recipe}")
    return np.array(v)


def test_budget(out, runs):
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    xs = np.array(list(BUDGETS)) / 46248 * 100
    offsets = {"E1": -0.045, "E4": -0.015, "decay": 0.015, "gtmask": 0.045}   # in log10 units
    for s, spec in SERIES.items():
        recipe = "gt" if s == "E1" else "semi_edge"
        vals = [test_values(runs, TEST_RUNS[s][n], n, recipe) for n in BUDGETS]
        m = np.array([v.mean() for v in vals])
        err = np.array([v.std() for v in vals])
        x = xs * 10 ** offsets[s]
        ax.errorbar(x, m, yerr=err, color=spec["color"], marker=spec["marker"], label=spec["label"],
                    capsize=2, elinewidth=1)
    ax.set_xscale("log")
    ax.set_xticks(xs, list(BUDGETS.values()))
    ax.minorticks_off()
    ax.set_xlabel("labeled images (share of the 46,248-image pool)")
    ax.set_ylabel("test AbsRel ↓")
    ax.legend(frameon=False)
    ax.set_title("Test set (654 images): error bars = std over 3 seeds where run", fontsize=9)
    fig.tight_layout()
    save(fig, out, "test_budget")


def test_checks_1(out, runs):
    rows = []
    for label, group in CHECKS_1:
        student = {"students_1_tiny": "tiny", "students_1_base": "base"}.get(group, "small")
        e1 = test_values(runs, [group], 462, "gt", student).mean()
        e4 = test_values(runs, [group], 462, "semi_edge", student).mean()
        rows.append((label, e1, e4))
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    y = np.arange(len(rows))[::-1]
    for yi, (_, e1, e4) in zip(y, rows):
        ax.plot([e4, e1], [yi, yi], color=GRID, lw=2.5, zorder=1)
        ax.text(max(e1, e4) + 0.002, yi, f"{(e4 - e1) / e1:+.0%}", va="center", fontsize=7.5, color=INK2)
    for s, col in (("E1", 1), ("E4", 2)):
        spec = SERIES[s]
        ax.scatter([r[col] for r in rows], y, color=spec["color"], marker=spec["marker"], s=30,
                   label=spec["label"], zorder=2, edgecolors="white", linewidths=0.8)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("test AbsRel ↓")
    ax.set_title("1% labels (462 images): the teacher's gain under each check", fontsize=9)
    ax.set_xlim(right=ax.get_xlim()[1] + 0.006)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.6, -0.05))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, out, "test_checks_1")


def test_errors(out, runs):
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"width_ratios": [1.2, 1]})
    xs = np.array(list(BUDGETS)) / 46248 * 100
    for s, ls in (("E1", "-"), ("E4", "-"), ("gtmask", "-")):
        spec = SERIES[s]
        recipe = "gt" if s == "E1" else "semi_edge"
        for view, style_, lab in (("raw", ":", None), ("aligned", ls, spec["label"])):
            m = [test_values(runs, TEST_RUNS[s][n], n, recipe, view=view).mean() for n in BUDGETS]
            a.plot(xs, m, color=spec["color"], marker=spec["marker"], ls=style_, label=lab,
                   alpha=1 if view == "aligned" else 0.45)
    a.set_xscale("log")
    a.set_xticks(xs, list(BUDGETS.values()))
    a.minorticks_off()
    a.set_xlabel("labeled images")
    a.set_ylabel("test AbsRel ↓")
    a.set_title("Scale-aligned (solid) and raw (dotted) AbsRel", fontsize=9)
    a.legend(frameon=False, fontsize=7.5)

    bins = [("near", "< 3 m"), ("mid", "3–6 m"), ("far", "> 6 m")]
    x = np.arange(len(bins))
    for i, (s, groups) in enumerate((("E1", ["fix_1_short"]), ("E4", ["fix_1_short"]))):
        spec = SERIES[s]
        recipe = "gt" if s == "E1" else "semi_edge"
        rs = [r for r in runs if r["group"] in groups and r["n_lab"] == 462 and r["recipe"] == recipe
              and r["model"] == "best"]
        v = [np.mean([r["metrics"][k]["AbsRel"] for r in rs]) for k, _ in bins]
        bars = b.bar(x + (i - 0.5) * 0.38, v, width=0.36, color=spec["color"], label=spec["label"],
                     edgecolor="white", linewidth=1)
        for bar, val in zip(bars, v):
            b.text(bar.get_x() + bar.get_width() / 2, val + 0.004, f"{val:.3f}", ha="center", fontsize=7,
                   color=INK2)
    share = [r for r in runs if r["group"] == "fix_1_short"][0]["metrics"]
    total = sum(share[k]["pixels"] for k, _ in bins)
    b.set_xticks(x, [f"{lab}\n{share[k]['pixels'] / total:.0%} of pixels" for k, lab in bins])
    b.grid(axis="x", visible=False)
    b.set_ylabel("test AbsRel ↓")
    b.set_title("1% labels: AbsRel by true depth (3 seeds)", fontsize=9)
    b.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    save(fig, out, "test_errors")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    style()
    runs = test_runs()
    print("Figures:")
    val_curves(out)
    epochs(out)
    hyperparams(out)
    test_budget(out, runs)
    test_checks_1(out, runs)
    test_errors(out, runs)


if __name__ == "__main__":
    main()
