"""Create a local review checklist without copying resume text."""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from scripts.benchmark_common import csv_rows
from scripts.benchmark_kaggle_parser import DEFAULT_CATEGORIES


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--csv", type=Path, default=Path("data/kaggle/Resume.csv"))
    cli.add_argument("--output", type=Path, default=Path("output/section_review.csv"))
    cli.add_argument("--per-category", type=int, default=10)
    args = cli.parse_args()
    if args.per_category < 1:
        cli.error("--per-category must be positive.")
    categories = defaultdict(set)
    for row in csv_rows(args.csv, ("ID", "Category")):
        category = row["Category"].strip().casefold().replace("-", " ").replace("_", " ")
        if category in DEFAULT_CATEGORIES and row["ID"].strip().isdigit():
            categories[category].add(row["ID"].strip())
    if not categories:
        cli.error("No eligible resume IDs were found.")
    rng = random.Random(42)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("ID", "category", "education_present", "skills_present",
                         "experience_present", "notes"))
        for category, ids in sorted(categories.items()):
            for item in rng.sample(sorted(ids), min(args.per_category, len(ids))):
                writer.writerow((item, category, "", "", "", ""))
    print(f"Review checklist: {args.output}")


if __name__ == "__main__":
    main()
