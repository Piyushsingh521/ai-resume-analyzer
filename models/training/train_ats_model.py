"""Train a local ATS regressor using the documented synthetic scoring heuristic."""
from pathlib import Path

import joblib
import numpy as np
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
TARGET_WEIGHTS = {
    "keyword_overlap_ratio": 45,
    "section_completeness": 20,
    "format_score": 8,
    "has_quantification": 7,
    "action_verb_ratio": 5,
    "word_count_normalized": 5,
    "skill_match_ratio": 5,
    "experience_relevance": 5,
}


def main():
    config = yaml.safe_load((ROOT / "config/config.yaml").read_text(encoding="utf-8"))
    seed = config["models"]["random_state"]
    names = config["ats"]["feature_names"]
    if len(names) != len(TARGET_WEIGHTS) or set(names) != set(TARGET_WEIGHTS):
        raise ValueError("ATS feature names do not match the training heuristic.")
    rng = np.random.default_rng(seed)
    features = rng.uniform(0, 1, (5000, len(names)))
    # Coverage features describe the same requirement evidence when skills are known.
    features[:, names.index("skill_match_ratio")] = features[:, names.index("keyword_overlap_ratio")]
    weights = np.array([TARGET_WEIGHTS[name] for name in names])
    targets = np.clip(features @ weights + rng.normal(0, 2, len(features)), 0, 100)
    x_train, x_test, y_train, y_test = train_test_split(
        features, targets, test_size=0.2, random_state=seed
    )
    model = RandomForestRegressor(n_estimators=100, max_features=1.0, random_state=seed)
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    print(f"Synthetic holdout MAE: {mean_absolute_error(y_test, predicted):.3f} points")
    print(f"Synthetic holdout R²: {r2_score(y_test, predicted):.3f}")
    model.fit(features, targets)
    path = ROOT / config["models"]["ats_regressor"]
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print(f"Saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
