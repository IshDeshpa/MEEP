#!/usr/bin/env python3
"""Plot average scan timings from scan_test --csv."""

import argparse
import csv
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
        low, high = min(visible_times), max(visible_times)
        margin = max((high - low) * 0.1, high * 0.02, 1e-9)
        zoom_ax.set_ylim(max(0, low - margin), high + margin)
        zoom_fig.tight_layout()
    else:
        print("No CPU/GPU crossings found at the sampled sizes.")

    if args.output:
        fig.savefig(args.output, dpi=150)
        if zoom_fig:
            zoom_path = args.output.with_name(args.output.stem + "_zoom" + args.output.suffix)
            zoom_fig.savefig(zoom_path, dpi=150)
    else:
        plt.show()


if __name__ == "__main__":
    main()
