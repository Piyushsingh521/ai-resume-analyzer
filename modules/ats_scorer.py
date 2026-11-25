"""Score resumes with the configured rubric and report a local model estimate."""
import json
import re
from pathlib import Path

import joblib
import yaml

from modules.gap_analyzer import CORE_SECTIONS, experience_alignment, skill_alignment, skill_coverage
from modules.jd_analyzer import JDAnalyzer
from nlp.similarity_engine import SimilarityEngine

ROOT = Path(__file__).resolve().parents[1]
METRIC = re.compile(
    r"(?:[$€£₹]\s*\d|\b\d[\d,]*(?:\.\d+)?\s*(?:%\+?|"
    r"(?:percent|users?|students?|milliseconds?|ms|seconds?|minutes?|hours?|days?|weeks?|"
    r"clients?|requests?|people|transactions?)\b))", re.I
)
LEADING_WORD = re.compile(r"^\s*(?:[-*•▪‣]\s*|\d+[.)]\s+)?([a-z]+)\b", re.I)
ADVICE = {
    "keyword_match": "Align the wording of relevant skills and accomplishments with the job description.",
    "section_completeness": "Add the missing resume sections where you have evidence to include.",
    "formatting": "Remove stray control characters and use consistent spacing and plain section headings.",
    "quantification": "Add verified outcomes, such as time saved or users served, to accomplishment bullets.",
    "action_verbs": "Start experience and project bullets with accurate action verbs such as Built or Analyzed.",
    "length": "Aim for the configured word range with relevant details and remove repeated material.",
}


class ATSScorer:
    def __init__(self, config=None):
        self.config = config if config is not None else yaml.safe_load(
            (ROOT / "config/config.yaml").read_text(encoding="utf-8"))
        self.model = joblib.load(ROOT / self.config["models"]["ats_regressor"])
        self.verbs = set(json.loads((ROOT / "data/training/action_verbs.json").read_text(encoding="utf-8")))
        self.similarity = SimilarityEngine()
        self.jd = JDAnalyzer()

    def score(self, parsed_resume, jd_text, *, jd_analysis=None):
        jd = jd_analysis if jd_analysis is not None else self.jd.analyze(jd_text)
        text = parsed_resume["raw_text"]
        sections = parsed_resume["sections"]
        lines = [line for name in ("experience", "projects")
                 for line in sections.get(name, "").splitlines() if line.strip()]
        similarity = self.similarity.compute_similarity(parsed_resume.get("cleaned_text", text), jd_text)
        low, high = self.config["ats"]["optimal_word_count"]
        words = len(text.split())
        matches, missing = skill_alignment(parsed_resume, jd)
        coverage = skill_coverage(matches, missing, jd)
        skill_ratio = coverage or 0
        # The denominator is job evidence, so unrelated resume details do not dilute coverage.
        if coverage is None:
            keyword_score = similarity["jd_term_coverage"]
        else:
            keyword_score = 100 * coverage
        exp = experience_alignment(parsed_resume, jd)
        exp_similarity = self.similarity.compute_similarity(sections.get("experience", ""), jd_text)["similarity_score"] / 100
        if exp["required_years"]:
            exp_similarity = (exp_similarity + min(1, (exp["estimated_years"] or 0) / exp["required_years"])) / 2
        format_issues = len(re.findall(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]|\t| {4,}", text))
        bullets = [line for line in lines if line.lstrip().startswith(("-", "*", "\u2022"))]
        if bullets:
            lines = bullets
        metrics = sum(bool(METRIC.search(line)) for line in lines)
        action_count = sum(m[1].lower() in self.verbs for line in lines
                           if (m := LEADING_WORD.match(line)))
        breakdown = dict(
            keyword_match=keyword_score,
            section_completeness=sum(weight for name, weight in
                                     zip(CORE_SECTIONS, (5, 25, 25, 30, 15))
                                     if sections.get(name, "").strip()),
            formatting=max(0, 100 - 5 * format_issues) if words else 0,
            quantification=100 * metrics / max(1, len(lines)),
            action_verbs=100 * action_count / max(1, len(lines)),
            length=100 * min((words / low) ** 0.5, 1, high / words) if words else 0,
        )
        features = dict(
            keyword_overlap_ratio=breakdown["keyword_match"] / 100,
            section_completeness=breakdown["section_completeness"] / 100,
            format_score=breakdown["formatting"] / 100,
            has_quantification=breakdown["quantification"] / 100,
            action_verb_ratio=breakdown["action_verbs"] / 100,
            word_count_normalized=breakdown["length"] / 100,
            skill_match_ratio=skill_ratio,
            experience_relevance=exp_similarity,
        )
        weights = self.config["ats"]["weights"]
        score = round(sum(weights[key] * value for key, value in breakdown.items()), 2)
        model_score = float(self.model.predict([[features[key] for key in self.config["ats"]["feature_names"]]])[0])
        priority = sorted(breakdown, key=lambda key: -weights[key] * (100 - breakdown[key]))
        recommendations = [dict(category=key, action=ADVICE[key],
                                potential_points=round(weights[key] * (100 - breakdown[key]), 2))
                           for key in priority if breakdown[key] < 100]
        grade = next((letter for cutoff, letter in ((90, "A"), (80, "B"), (70, "C"), (60, "D"))
                      if score >= cutoff), "F")
        return dict(final_score=score, overall_score=score, grade=grade,
                    breakdown={key: round(value, 2) for key, value in breakdown.items()},
                    model_score=round(model_score, 2), model_features=features,
                    evidence=dict(reviewed_lines=len(lines), quantified_lines=metrics,
                                  action_lines=action_count),
                    recommendations=recommendations, similarity_data=similarity)
