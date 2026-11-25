"""Train the section classifier and evaluate on unseen seed template families."""
import csv
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]


def main():
    config = yaml.safe_load((ROOT / "config/config.yaml").read_text(encoding="utf-8"))
    seed = config["models"]["random_state"]
    with (ROOT / "data/training/resume_sections.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    counts = Counter()
    groups = []
    for row in rows:
        label = row["label"]
        # The seed generator emits ten consecutive variants per family per label.
        groups.append(counts[label] // 10)
        counts[label] += 1
    if len(counts) != 9 or set(counts.values()) != {60}:
        raise ValueError("Grouped evaluation requires the original 60 ordered seed rows per label.")
    seed_count = len(rows)
    with (ROOT / "data/training/resume_sections_curated.csv").open(encoding="utf-8", newline="") as source:
        curated = list(csv.DictReader(source))
    if any(row["label"] not in counts for row in curated):
        raise ValueError("Curated sections must use the established labels.")
    # Rotate independently written examples through the same six folds.
    curated_counts = Counter()
    for row in curated:
        label = row["label"]
        groups.append(curated_counts[label] % 6)
        curated_counts[label] += 1
    rows.extend(curated)
    texts = [row["text"] for row in rows]
    labels = [row["label"] for row in rows]
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000,
                                  sublinear_tf=True)),
        ("classifier", LinearSVC(random_state=seed, C=2)),
    ])
    predicted = cross_val_predict(pipeline, texts, labels, groups=np.array(groups),
                                  cv=GroupKFold(n_splits=6))
    print("Grouped seed benchmark:")
    print(classification_report(labels[:seed_count], predicted[:seed_count], digits=3, zero_division=0))
    print("Curated examples (out-of-fold):")
    print(classification_report(labels[seed_count:], predicted[seed_count:], digits=3, zero_division=0))
    pipeline.fit(texts, labels)
    for key, model in (
        ("section_classifier", pipeline),
        ("tfidf_vectorizer", pipeline.named_steps["tfidf"]),
    ):
        path = ROOT / config["models"][key]
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, path)
        print(f"Saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
