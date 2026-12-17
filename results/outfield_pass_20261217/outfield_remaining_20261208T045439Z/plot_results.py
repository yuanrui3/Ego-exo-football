"""Draw the per-match and equal-weight AP contrasts from the aggregate report."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import tempfile


ROOT = Path(__file__).resolve().parent


def percent_point(value):
    return f"{value:+.1f}".replace("-", "−")


def read_estimate(metric):
    point = float(metric["delta"]) * 100
    low, high = (float(v) * 100 for v in metric["ci95"])
    if not all(math.isfinite(v) for v in (point, low, high)) or low > high:
        raise ValueError("Every plotted AP contrast requires a finite estimate and interval")
    return point, low, high


def plot(summary, fixtures, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    arm = summary["primary_arm"]
    games = sorted(summary["by_match"].items(), key=lambda entry: int(entry[0]))
    if not games:
        raise ValueError("No match-level estimates supplied")
    rows = [
        (fixtures[match].replace(" vs ", " v "), int(record["passes"]),
         *read_estimate(record["arms"][arm]["ap"]))
        for match, record in games
    ]
    pooled = read_estimate(summary["cross_game"]["arms"][arm]["macro_ap"])
    ink, muted, grid = "#162a38", "#495d69", "#dae3e7"
    blue, accent = "#285f85", "#92390c"
    count = len(rows)
    fig = plt.figure(figsize=(11.5, max(4.9, 2.8 + 0.41 * count)), facecolor="white")
    # Keep full team names, intervals, pass counts, and effect labels aligned.
    layout = fig.add_gridspec(
        1, 4, width_ratios=[3.45, 5.25, .9, .95],
        left=.055, right=.966, top=.77, bottom=.27, wspace=.06,
    )
    labels, effects, delta, ns = [fig.add_subplot(layout[0, col]) for col in range(4)]
    for axis in (labels, effects, delta, ns):
        axis.set_ylim(-1.6, count - .35)
        for spine in axis.spines.values():
            spine.set_visible(False)
        axis.set_yticks([])
    for axis in (labels, delta, ns):
        axis.set_xticks([])
        axis.set_xlim(0, 1)
    for axis, wording, x, align in (
        (labels, "MATCH", 0, "left"), (delta, "Δ AP (PP)", 1, "right"),
        (ns, "PASSES", 1, "right"),
    ):
        axis.text(x, 1.04, wording, transform=axis.transAxes, ha=align, va="bottom",
                  color=muted, fontsize=8.7, fontweight="bold")
    labels_for_plot = [(fixture, f"{n:,}", estimate, lo, hi) for fixture, n, estimate, lo, hi in rows]
    labels_for_plot.append(("Match average", "", *pooled))
    minimum = min([0] + [min(lo, point) for _, _, point, lo, _ in labels_for_plot])
    maximum = max([0] + [max(hi, point) for _, _, point, _, hi in labels_for_plot])
    padding = max(.8, (maximum - minimum) * .075)
    effects.set_xlim(minimum - padding, maximum + padding)
    effects.xaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 2.5, 5, 10]))
    effects.grid(axis="x", color=grid, linestyle=":", linewidth=.8)
    effects.axvline(0, color="#596d78", linewidth=1.35)
    effects.tick_params(axis="x", colors=muted, labelsize=9, length=0, pad=7)

    for index, (match, n, point, lo, hi) in enumerate(labels_for_plot):
        mean = index == count
        y = -1.05 if mean else count - 1 - index
        color = accent if mean else blue
        font = "bold" if mean else "normal"
        if mean:
            for axis in (labels, effects, delta, ns):
                axis.axhline(-.5, color=grid, lw=.85)
        labels.text(0, y, match, color=ink, fontweight=font, fontsize=10.1, va="center")
        effects.hlines(y, lo, hi, color=color, linewidth=2, zorder=3)
        effects.vlines([lo, hi], y - .10, y + .10, color=color, linewidth=1.1, zorder=3)
        effects.plot(point, y, marker="D" if mean else "o", color=color, markersize=7,
                     markeredgecolor="white", markeredgewidth=.6, zorder=4)
        delta.text(1, y, percent_point(point), color=color, ha="right", va="center",
                   fontweight=font, fontsize=10.4)
        ns.text(1, y, n, color=muted, ha="right", va="center", fontsize=10.0)

    fig.text(.055, .944, "Predicting pass incompletion with learned head orientation",
             color=ink, fontsize=17.2, fontweight="bold", va="top")
    fig.text(.055, .864, "Change in average precision from direction of travel, in percentage points",
             color=muted, fontsize=11, va="top")
    effects.set_xlabel("Positive values favor learned orientation", fontsize=10, color=ink, labelpad=9)
    fig.text(.055, .104, "Circles show match estimates. Bars show 95% intervals from resampling 60-second blocks within each match.",
             fontsize=9.2, color=muted, va="top")
    fig.text(.055, .056, "The diamond gives each match equal weight. Its 95% interval comes from resampling whole matches.",
             fontsize=9.2, color=muted, va="top")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(f".{destination.stem}.{os.getpid()}.tmp.png")
    try:
        fig.savefig(tmp, format="png", dpi=190, facecolor="white")
        os.replace(tmp, destination)
    finally:
        plt.close(fig)
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=ROOT / "summary.json")
    parser.add_argument("--protocol", type=Path, default=ROOT / "protocol.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outfield_pass_ap.png")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="scan-prior-plot-") as runtime:
        os.environ.setdefault("MPLCONFIGDIR", runtime)
        summary = json.loads(args.summary.read_text(encoding="utf-8-sig"))
        fixtures = json.loads(args.protocol.read_text(encoding="utf-8-sig"))["fixtures"]
        plot(summary, fixtures, args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
