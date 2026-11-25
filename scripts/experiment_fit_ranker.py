"""Train a candidate ordinal fit ranker without changing the production model."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from modules.ats_scorer import ATSScorer
from modules.resume_parser import ResumeParser
from scripts.benchmark_common import csv_rows, write_report
from scripts.benchmark_hf_fit import LABELS, summarize

COLUMNS = ("resume_text", "job_description_text", "label")


def fingerprint(text):
    return sha256(" ".join(text.casefold().split()).encode()).digest()


def load(path):
    mapping = {label.casefold(): index for index, label in enumerate(LABELS)}
    for row in csv_rows(path, COLUMNS):
        resume, job, name = (row[key].strip() for key in COLUMNS)
        if resume and job and name.casefold() in mapping:
            yield resume, job, mapping[name.casefold()], fingerprint(resume), fingerprint(job)


def feature_row(result):
    return [
        *result["model_features"].values(),
        result["similarity_data"]["similarity_score"] / 100,
        result["similarity_data"]["jd_term_coverage"] / 100,
    ]


def run(train, test):
    held_out = list(load(test))
    if not held_out:
        raise ValueError("The test file has no valid labeled pairs.")
    test_jobs = {row[4] for row in held_out}
    test_resumes = {row[3] for row in held_out}
    development = {}
    dropped = Counter()
    for row in load(train):
        if row[4] in test_jobs:
            dropped["test_job_overlap"] += 1
        else:
            key = (row[3], row[4])
            if key in development:
                dropped["duplicate_training_pair"] += 1
            else:
                development[key] = row
    rows = list(development.values())
    if len({row[4] for row in rows}) < 2:
        raise ValueError("At least two development jobs must remain after excluding test jobs.")
    fit, validation = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                           .split(rows, groups=[row[4].hex() for row in rows]))
    if {rows[i][2] for i in fit} != set(range(len(LABELS))):
        raise ValueError("The development training partition needs examples of every fit label.")
    parser, scorer = ResumeParser(), ATSScorer()

    def score(row):
        return scorer.score(parser.parse(row[0]), row[1])

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    model.fit([feature_row(score(rows[i])) for i in fit], [rows[i][2] for i in fit])

    def evaluate(records):
        scores = {name: {label: [] for label in LABELS}
                  for name in ("final_score", "model_score", "learned_rank_score")}
        for row in records:
            result = score(row)
            probabilities = model.predict_proba([feature_row(result)])[0]
            # Expected ordinal label, rescaled for display. This is not a calibrated ATS score.
            result["learned_rank_score"] = float(50 * (probabilities @ model.classes_))
            for key, values in scores.items():
                values[LABELS[row[2]]].append(result[key])
        return {key: summarize(group) for key, group in scores.items()}

    fit_resumes = {rows[i][3] for i in fit}
    report = dict(
        training_rows=len(fit), development_rows=len(validation), test_rows=len(held_out),
        dropped=dict(dropped),
        test_resume_overlap_rows=sum(rows[i][3] in test_resumes for i in fit),
        development_resume_overlap_rows=sum(rows[i][3] in fit_resumes for i in validation),
        development=evaluate(rows[i] for i in validation), test=evaluate(held_out),
    )
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train", type=Path, default=Path("data/train.csv"))
    cli.add_argument("--test", type=Path, default=Path("data/test.csv"))
    cli.add_argument("--output", type=Path, default=Path("output/fit_ranker_experiment.json"))
    args = cli.parse_args()
    if args.train.resolve() == args.test.resolve():
        cli.error("Training and test files must be different.")
    result = run(args.train, args.test)
    write_report(args.output, "fit_ranker_experiment", result)
    for split in ("development", "test"):
        for method, metrics in result[split].items():
            print(split, method, "rho:", metrics["spearman_rho"],
                  "pairwise agreement:", metrics["separation_accuracy"])


if __name__ == "__main__":
    main()
