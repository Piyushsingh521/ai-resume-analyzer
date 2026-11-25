"""Run with python -m scripts.benchmark_kaggle_parser Resume.csv."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from modules.ocr_engine import OCREngine
from modules.resume_parser import HEADINGS, ResumeParser
from scripts.benchmark_common import REPORT, csv_rows, write_report

DEFAULT_CATEGORIES = ("information technology", "engineering", "hr", "finance")


def rate(numerator, denominator):
    return round(numerator / denominator, 6) if denominator else None


def section_accuracy(parser, labels_path):
    if labels_path is None:
        return {"accuracy": None, "reviewed_blocks": 0,
                "note": "Kaggle Category labels whole resumes, not sections."}
    counts = defaultdict(Counter)
    for row in csv_rows(labels_path, ("text", "section")):
        label = row["section"].strip().casefold()
        if label not in HEADINGS or not row["text"].strip():
            raise ValueError("Reviewed section labels must use parser labels and nonempty text.")
        predicted = str(parser.section_classifier.predict([row["text"]])[0])
        counts[label]["reviewed"] += 1
        counts[label]["correct"] += predicted == label
    count = sum(item["reviewed"] for item in counts.values())
    correct = sum(item["correct"] for item in counts.values())
    return {"accuracy": rate(correct, count), "reviewed_blocks": count,
            "method": "Classifier fallback on independently reviewed text blocks",
            "by_section": {key: dict(value) for key, value in sorted(counts.items())}}


def benchmark(csv_path, categories, limit, pdf_dir=None, pdf_limit=20, labels=None):
    parser = ResumeParser()
    results = defaultdict(Counter)
    seen_ids = set()
    for row in csv_rows(csv_path, ("ID", "Resume_str", "Category")):
        category = row["Category"].strip().casefold().replace("-", " ").replace("_", " ")
        if category not in categories or results[category]["sampled"] >= limit:
            continue
        if row["ID"] and row["ID"] in seen_ids:
            continue
        seen_ids.add(row["ID"])
        stats = results[category]
        stats["sampled"] += 1
        if not row["Resume_str"].strip():
            stats["blank_input"] += 1
            continue
        try:
            resume = parser.parse(row["Resume_str"])
            stats["parsed"] += 1
            stats["skills"] += len({skill.casefold() for group in resume["skills"].values() for skill in group})
            stats["email"] += bool(resume["contact"]["email"])
            stats["phone"] += bool(resume["contact"]["phone"])
            for label, body in resume["sections"].items():
                if body.strip():
                    stats[f"section:{label}"] += 1
        except Exception as error:
            stats[f"error:{type(error).__name__}"] += 1
    summary = {}
    for category in sorted(categories):
        stats = results[category]
        n = stats["parsed"]
        summary[category] = dict(sampled=stats["sampled"], parsed=n,
                                 average_skills=rate(stats["skills"], n),
                                 email_detection_rate=rate(stats["email"], n),
                                 phone_detection_rate=rate(stats["phone"], n),
                                 section_coverage={label: rate(stats[f"section:{label}"], n) for label in HEADINGS},
                                 issues={k: v for k, v in stats.items() if k == "blank_input" or k.startswith("error:")})
    pdf = Counter()
    if pdf_dir is not None:
        engine = OCREngine()
        for path in sorted(p for p in Path(pdf_dir).rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")[:pdf_limit]:
            pdf["sampled"] += 1
            try:
                text = engine.extract(path)["cleaned_text"]
                outcome = "clean_nonempty" if text.strip() and "\ufffd" not in text and not any(ord(c) < 32 and c not in "\n\t\r" for c in text) else "empty_or_invalid"
                pdf[outcome] += 1
            except Exception as error:
                pdf[f"error:{type(error).__name__}"] += 1
    return dict(by_category=summary, section_classification=section_accuracy(parser, labels),
                contact_note="Detection fraction among parsed resumes. Verified contact presence is unknown.",
                pdf=dict(pdf) if pdf_dir is not None else None)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("csv", type=Path)
    cli.add_argument("--categories", nargs="+", default=DEFAULT_CATEGORIES)
    cli.add_argument("--per-category", type=int, default=50)
    cli.add_argument("--pdf-dir", type=Path)
    cli.add_argument("--pdf-limit", type=int, default=20)
    cli.add_argument("--section-labels", type=Path, help="Reviewed CSV with text and section columns")
    cli.add_argument("--output", type=Path, default=REPORT)
    args = cli.parse_args()
    if min(args.per_category, args.pdf_limit) < 1 or (args.pdf_dir and not args.pdf_dir.is_dir()):
        cli.error("Limits must be positive and the optional PDF directory must exist.")
    categories = {x.strip().casefold().replace("-", " ").replace("_", " ") for x in args.categories}
    result = benchmark(args.csv, categories, args.per_category, args.pdf_dir, args.pdf_limit, args.section_labels)
    print("Category                  Parsed/Selected   Mean skills  Email rate  Phone rate")
    for category, row in result["by_category"].items():
        print(f"{category:25} {row['parsed']:>5}/{row['sampled']:<10} "
              f"{str(row['average_skills']):>11} {str(row['email_detection_rate']):>11} {str(row['phone_detection_rate']):>11}")
    print("Section accuracy:", result["section_classification"])
    print("Section coverage by category:", {category: row["section_coverage"] for category, row in result["by_category"].items()})
    print("PDF check:", result["pdf"])
    write_report(args.output, "kaggle_parser", result)
    if not any(row["parsed"] for row in result["by_category"].values()):
        raise SystemExit("No matching resumes were successfully parsed.")


if __name__ == "__main__":
    main()
