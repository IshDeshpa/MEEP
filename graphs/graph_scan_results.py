#!/usr/bin/env python3
"""Plot average scan timings from scan_test --csv."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv_file", nargs="?", type=Path,
        default=Path(__file__).with_name("scan_results.csv"),
        help="input CSV (default: scan_results.csv beside this script)",
    )
    parser.add_argument("-o", "--output", type=Path, help="save the graph to this file instead of displaying it")
    args = parser.parse_args()

    series = defaultdict(list)
    with args.csv_file.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"variant", "size", "average_ms"}
        if not required.issubset(reader.fieldnames or []):
            parser.error("CSV must contain variant, size, and average_ms columns")
        for row in reader:
            series[row["variant"]].append((int(row["size"]), float(row["average_ms"])))

    if not series:
        parser.error("CSV contains no scan results")

    for points in series.values():
        points.sort()

    def plot(title):
        fig, ax = plt.subplots(figsize=(11, 6))
        for variant, points in series.items():
            sizes, timings = zip(*points)
            ax.plot(sizes, timings, marker="o", markersize=4, label=variant)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Input size (elements)")
        ax.set_ylabel("Average time (ms)")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        return fig, ax

    def zoom_y_axis(ax, values):
        # Use the interquartile range to keep isolated extremes from flattening
        # the cluster. Points outside the resulting limits are clipped.
        values = sorted(values)
        def percentile(fraction):
            index = (len(values) - 1) * fraction
            lower = math.floor(index)
            upper = math.ceil(index)
            return values[lower] + (values[upper] - values[lower]) * (index - lower)

        q1, q3 = percentile(0.25), percentile(0.75)
        spread = q3 - q1
        retained = [value for value in values if q1 - 1.5 * spread <= value <= q3 + 1.5 * spread]
        low, high = min(retained), max(retained)
        margin = max((high - low) * 0.1, high * 0.02, 1e-9)
        ax.set_ylim(max(0, low - margin), high + margin)
        clipped = len(values) - len(retained)
        if clipped:
            ax.text(0.01, 0.99, f"{clipped} outlier point(s) excluded from y-axis scaling",
                    transform=ax.transAxes, va="top", fontsize="small")

    fig, _ = plot("Scan performance")
    fig.tight_layout()

    # Detect crossings at shared sample sizes. The plot connects samples with
    # straight lines in log2(size), so the crossing lies between these points.
    cpu = dict(series.get("naiveCPU", []))
    intervals = []
    for variant, points in series.items():
        if variant == "naiveCPU":
            continue
        common = [(size, timing - cpu[size]) for size, timing in points if size in cpu]
        for (left, diff_left), (right, diff_right) in zip(common, common[1:]):
            if diff_left == 0 or diff_right == 0 or (diff_left < 0 < diff_right) or (diff_right < 0 < diff_left):
                intervals.append((left, right))

    zoom_fig = None
    if intervals:
        left = min(interval[0] for interval in intervals)
        right = max(interval[1] for interval in intervals)
        zoom_fig, zoom_ax = plot("Scan performance near CPU/GPU crossings")
        zoom_ax.set_xlim(left / 1.2, right * 1.2)
        visible_times = [timing for points in series.values() for size, timing in points
                         if left <= size <= right]
        zoom_y_axis(zoom_ax, visible_times)
        zoom_fig.tight_layout()
    else:
        print("No CPU/GPU crossings found at the sampled sizes.")

    # Cover all input sizes with adjacent ranges spanning two powers of two.
    all_sizes = [size for points in series.values() for size, _ in points]
    first_power = math.floor(math.log2(min(all_sizes)) / 2) * 2
    last_power = math.ceil(math.log2(max(all_sizes)))
    range_figures = []
    for power in range(first_power, last_power, 2):
        left, right = 2 ** power, 2 ** (power + 2)
        visible_times = [timing for points in series.values() for size, timing in points
                         if left <= size <= right]
        if not visible_times:
            continue
        # Compare variants on the sizes they all have in this range, so a
        # short series cannot win merely by omitting larger inputs.
        range_points = {
            variant: {size: timing for size, timing in points if left <= size <= right}
            for variant, points in series.items() if variant != "dynamic"
        }
        range_points = {variant: points for variant, points in range_points.items() if points}
        shared_sizes = set.intersection(*(set(points) for points in range_points.values())) if range_points else set()
        if shared_sizes:
            averages = {variant: sum(points[size] for size in shared_sizes) / len(shared_sizes)
                        for variant, points in range_points.items()}
            best = min(averages, key=averages.get)
            print(f"2^{power}–2^{power + 2}: {best} "
                  f"({averages[best]:.6g} ms average across {len(shared_sizes)} shared size(s))")
        else:
            print(f"2^{power}–2^{power + 2}: no sizes shared by all variants")
        range_fig, range_ax = plot(f"Scan performance: 2^{power} to 2^{power + 2}")
        range_ax.set_xlim(left, right)
        zoom_y_axis(range_ax, visible_times)
        range_fig.tight_layout()
        range_figures.append((power, range_fig))

    if args.output:
        fig.savefig(args.output, dpi=150)
        if zoom_fig:
            zoom_path = args.output.with_name(args.output.stem + "_zoom" + args.output.suffix)
            zoom_fig.savefig(zoom_path, dpi=150)
        for power, range_fig in range_figures:
            range_path = args.output.with_name(
                f"{args.output.stem}_2^{power}_to_2^{power + 2}{args.output.suffix}"
            )
            range_fig.savefig(range_path, dpi=150)
    else:
        plt.show()


if __name__ == "__main__":
    main()
