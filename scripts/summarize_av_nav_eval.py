#!/usr/bin/env python3
"""Summarize Habitat AV-Nav per-episode evaluation JSON files."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Dict, List, Tuple


def load_stats_file(spec: str) -> Tuple[str, Dict[str, Dict[str, float]]]:
    split, separator, path = spec.partition("=")
    if not separator or not split or not path:
        raise ValueError(f"Expected SPLIT=PATH, got: {spec}")

    stats_path = Path(path)
    if not stats_path.is_file():
        raise FileNotFoundError(f"Evaluation stats not found: {stats_path}")

    with stats_path.open(encoding="utf-8") as stream:
        episodes = json.load(stream)
    if not isinstance(episodes, dict) or not episodes:
        raise ValueError(f"Expected non-empty episode stats object in {stats_path}")
    return split, episodes


def summarize_episodes(episodes: Dict[str, Dict[str, float]]) -> Dict[str, object]:
    metric_values: Dict[str, List[float]] = {}
    for episode_stats in episodes.values():
        for metric, value in episode_stats.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                number = float(value)
                if math.isfinite(number):
                    metric_values.setdefault(metric, []).append(number)

    metrics = {}
    for metric, values in sorted(metric_values.items()):
        metrics[metric] = {
            "mean": statistics.mean(values),
            "median": statistics.median(values),
            "std": statistics.pstdev(values),
            "min": min(values),
            "max": max(values),
        }

    result: Dict[str, object] = {
        "episodes": len(episodes),
        "metrics": metrics,
    }
    if "success" in metrics:
        result["success_rate_percent"] = metrics["success"]["mean"] * 100
    return result


def write_reports(summaries: Dict[str, Dict[str, object]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "evaluation_summary.json"
    summary_path.write_text(
        json.dumps(summaries, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    csv_path = output_dir / "evaluation_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "episodes", "metric", "mean", "median", "std", "min", "max"])
        for split, summary in summaries.items():
            metrics = summary["metrics"]
            for metric, values in metrics.items():
                writer.writerow([
                    split,
                    summary["episodes"],
                    metric,
                    values["mean"],
                    values["median"],
                    values["std"],
                    values["min"],
                    values["max"],
                ])

    print("\nEvaluation summary")
    for split, summary in summaries.items():
        print(f"\n{split}: {summary['episodes']} episodes")
        if "success_rate_percent" in summary:
            print(f"  success rate: {summary['success_rate_percent']:.2f}%")
        print(f"  {'metric':30} {'mean':>12} {'median':>12} {'std':>12} {'min':>12} {'max':>12}")
        for metric, values in summary["metrics"].items():
            print(
                f"  {metric:30} {values['mean']:12.4f} {values['median']:12.4f} "
                f"{values['std']:12.4f} {values['min']:12.4f} {values['max']:12.4f}"
            )

    print(f"\nJSON summary: {summary_path}")
    print(f"CSV summary:  {csv_path}")
    write_plot(summaries, output_dir)


def write_plot(summaries: Dict[str, Dict[str, object]], output_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Plot skipped: matplotlib is not installed. Install matplotlib and rerun this script to create it.")
        return

    splits = list(summaries)
    primary_metrics = ("success", "spl", "softspl")
    available_metrics = [
        metric
        for metric in primary_metrics
        if any(metric in summary["metrics"] for summary in summaries.values())
    ]
    if not available_metrics:
        print("Plot skipped: no success/SPL metrics were found in the evaluation files.")
        return

    figure, axis = plt.subplots(figsize=(max(8, len(splits) * 2.5), 5))
    width = 0.8 / len(available_metrics)
    positions = list(range(len(splits)))
    for metric_index, metric in enumerate(available_metrics):
        means = []
        deviations = []
        for split in splits:
            values = summaries[split]["metrics"].get(metric)
            multiplier = 100 if metric == "success" else 1
            means.append(values["mean"] * multiplier if values else 0)
            deviations.append(values["std"] * multiplier if values else 0)
        offsets = [
            position - 0.4 + width * (metric_index + 0.5)
            for position in positions
        ]
        axis.bar(
            offsets,
            means,
            width,
            yerr=deviations,
            capsize=3,
            label="Success (%)" if metric == "success" else metric.upper(),
        )

    axis.set_xticks(positions)
    axis.set_xticklabels(splits, rotation=15, ha="right")
    axis.set_ylabel("Success rate (%) / SPL")
    axis.set_title("Replica AV-Nav evaluation")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    plot_path = output_dir / "evaluation_metrics.png"
    figure.savefig(plot_path, dpi=160)
    plt.close(figure)
    print(f"Plot:         {plot_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "stats_files",
        nargs="+",
        metavar="SPLIT=PATH",
        help="Habitat per-episode JSON stats file(s), labeled with their split",
    )
    args = parser.parse_args()

    summaries = {}
    for spec in args.stats_files:
        split, episodes = load_stats_file(spec)
        if split in summaries:
            raise ValueError(f"Duplicate split: {split}")
        summaries[split] = summarize_episodes(episodes)
    write_reports(summaries, args.output_dir)


if __name__ == "__main__":
    main()
