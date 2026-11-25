"""Run with python -m scripts.benchmark_hf_fit path/to/local_test.csv."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import mean, median

from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from modules.ats_scorer import ATSScorer
from modules.resume_parser import ResumeParser
from scripts.benchmark_common import REPORT, csv_rows, write_report

LABELS = ("No Fit", "Potential Fit", "Good Fit")
THRESHOLDS = (lambda s: s < 40, lambda s: 50 <= s <= 70, lambda s: s > 70)


def summarize(groups):
    by_label, pairwise, orders, values = {}, {}, [], []
    for i, label in enumerate(LABELS):
        scores = [float(score) for score in groups[label]]
        by_label[label] = dict(count=len(scores), mean=round(mean(scores), 4) if scores else None,
                               median=round(median(scores), 4) if scores else None,
                               expected_band_rate=round(mean(map(THRESHOLDS[i], scores)), 6) if scores else None)
        orders.extend([i] * len(scores))
        values.extend(scores)
        for low in LABELS[:i]:
            lower = [float(score) for score in groups[low]]
            pairwise[f"{label} > {low}"] = round(float(roc_auc_score(
                [0] * len(lower) + [1] * len(scores), lower + scores)), 6) if lower and scores else None
    available = [score for score in pairwise.values() if score is not None]
    rho = (round(float(spearmanr(orders, values).statistic), 6)
           if len(set(orders)) > 1 and len(set(values)) > 1 else None)
    means = [by_label[label]["mean"] for label in LABELS]
    return dict(by_label=by_label, pairwise_separation=pairwise, spearman_rho=rho,
                separation_accuracy=round(mean(available), 6) if available else None,
                ordered_means=means[0] < means[1] < means[2] if all(v is not None for v in means) else None)


def benchmark(path, per_label=None):
    parser, scorer = ResumeParser(), ATSScorer()
    scores = {key: {label: [] for label in LABELS} for key in ("final_score", "model_score")}
    labels = {label.casefold(): label for label in LABELS}
    selected, issues = Counter(), Counter()
    for row in csv_rows(path, ("resume_text", "job_description_text", "label")):
        label = labels.get(row["label"].strip().casefold())
        if label is None:
            issues["unknown_label"] += 1
            continue
        if per_label is not None and selected[label] >= per_label:
            continue
        selected[label] += 1
        text, jd = row["resume_text"], row["job_description_text"]
        if not text.strip() or not jd.strip():
            issues["blank_input"] += 1
            continue
        try:
            result = scorer.score(parser.parse(text), jd)
            pair = {key: float(result[key]) for key in scores}
            if not all(0 <= value <= 100 for value in pair.values()):
                raise ValueError("Score outside expected range")
        except Exception as error:
            issues[f"error:{type(error).__name__}"] += 1
            continue
        for key, value in pair.items():
            scores[key][label].append(value)
    return dict(selected=dict(selected), issues=dict(issues),
                metrics={key: summarize(group) for key, group in scores.items()},
                separation_note="Macro average over available label pairs. Each pair scores 1 for correct order, 0.5 for a tie and 0 for reversed order.",
                band_note="No Fit <40; Potential Fit 50–70 inclusive; Good Fit >70. Bands are diagnostic, not decision thresholds.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("csv", type=Path, help="Local Hugging Face export or CSV slice. Use the held-out split for evaluation.")
    cli.add_argument("--per-label", type=int, help="Take at most this many rows from each class")
    cli.add_argument("--output", type=Path, default=REPORT)
    args = cli.parse_args()
    if args.per_label is not None and args.per_label < 1:
        cli.error("--per-label must be positive.")
    result = benchmark(args.csv, args.per_label)
    for key, metrics in result["metrics"].items():
        print(f"\n{key:15} {'Fit label':15} {'Count':>6} {'Mean':>8} {'Median':>8} {'In band':>8}")
        for label, row in metrics["by_label"].items():
            print(f"{'':15} {label:15} {row['count']:6} {str(row['mean']):>8} "
                  f"{str(row['median']):>8} {str(row['expected_band_rate']):>8}")
        print("Spearman:", metrics["spearman_rho"], "Separation:", metrics["separation_accuracy"])
        print("Pairwise:", metrics["pairwise_separation"])
    print("Issues:", result["issues"])
    write_report(args.output, "hf_fit", result)
    if not any(row["count"] for row in result["metrics"]["final_score"]["by_label"].values()):
        raise SystemExit("No valid resume–job pairs were scored.")


if __name__ == "__main__":
    main()
