from modules.ats_scorer import ATSScorer
from modules.resume_parser import ResumeParser
from scripts.verify_phase45 import JD, RESUME


def test_scoring_reports_weighted_and_random_forest_results():
    parser, scorer = ResumeParser(), ATSScorer()
    result = scorer.score(parser.parse(RESUME), JD)
    weights = scorer.config["ats"]["weights"]
    assert abs(result["final_score"] - sum(weights[k] * v for k, v in result["breakdown"].items())) < 0.02
    features = [result["model_features"][k] for k in scorer.config["ats"]["feature_names"]]
    assert result["model_score"] == round(float(scorer.model.predict([features])[0]), 2)
    assert result["final_score"] > scorer.score(parser.parse(""), JD)["final_score"]
