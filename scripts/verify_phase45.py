"""Verify Phase 4 and 5 on a synthetic resume. Run from the project root."""
import argparse
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from modules.ats_scorer import ATSScorer
from modules.gap_analyzer import GapAnalyzer
from modules.interview_prep_planner import InterviewPrepPlanner
from modules.jd_analyzer import JDAnalyzer
from modules.perfect_resume_builder import PerfectResumeBuilder
from modules.resume_parser import ResumeParser

RESUME = """Jane Smith
jane.smith@example.com

Summary: Backend developer with 3 years of experience.
Skills: Java, Python, SQL, Internal workflow tooling
Experience
Developer at Example Systems | 2020-2023
- Was responsible for testing Python services used by 40 users.
Education: Bachelor of Science
"""
JD = "Role: Backend developer\nRequirements: Python, SQL and Docker. 2 years of experience."


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--strict", action="store_true", help="Require PDF and DOCX export checks.")
    args = cli.parse_args()
    parser = ResumeParser()
    scorer = ATSScorer()
    resume = parser.parse(RESUME)
    jd = JDAnalyzer().analyze(JD)
    ats = scorer.score(resume, JD, jd_analysis=jd)
    assert ats == scorer.score(resume, JD)
    assert len(ats["breakdown"]) == 6 and 0 <= ats["model_score"] <= 100
    assert 0 <= ats["final_score"] <= 100
    assert ats["breakdown"]["quantification"] > 0
    priority = [item["potential_points"] for item in ats["recommendations"]]
    assert priority == sorted(priority, reverse=True)
    assert ats["final_score"] > scorer.score(parser.parse("Pastry decoration."), JD)["final_score"]
    gaps = GapAnalyzer().analyze(resume, jd, ats)
    assert gaps["missing_skills"] == ["Docker"] and "projects" in gaps["missing_sections"]
    assert "docker" in gaps["keyword_gaps"]
    assert gaps["experience_gaps"]["status"] == "meets"
    assert 0 <= gaps["overall_readiness"] <= 100
    planner = InterviewPrepPlanner()
    phases = {"Foundation", "Practice", "Sharpening"}
    for days in (1, 2, 3, 7, 14):
        plan = planner.generate_plan(resume, jd, gaps, days=days, hours_per_day=1.5)
        assert [row["day"] for row in plan["schedule"]] == list(range(1, days + 1))
        assert plan["schedule"][0]["topic"] == "Docker"
        assert sum(row["hours"] for row in plan["schedule"]) == 1.5 * days
        assert {item["phase"] for row in plan["schedule"] for item in row["activities"]} == phases
    with TemporaryDirectory() as directory:
        builder = PerfectResumeBuilder(directory)
        optimized = builder.build(resume, jd, gaps)
        assert set(optimized["skills"][:2]) == {"Python", "SQL"}
        assert "Docker" not in optimized["skills"]
        assert "Internal workflow tooling" in optimized["sections"]["skills"]
        assert "Tested Python services used by 40 users" in optimized["sections"]["experience"]
        assert "Was responsible for" in resume["sections"]["experience"]
        exports = "skip: fpdf2 or python-docx unavailable"
        if all(importlib.util.find_spec(name) for name in ("fpdf", "docx")):
            from docx import Document

            paths = builder.export(optimized)
            assert Path(paths["pdf"]).read_bytes().startswith(b"%PDF-")
            body = "\n".join(p.text for p in Document(paths["docx"]).paragraphs)
            assert "Tested Python services used by 40 users" in body and "Docker" not in body
            exports = "pass"
    print(json.dumps(dict(weighted_ats=ats["final_score"], random_forest=ats["model_score"],
                          readiness=gaps["overall_readiness"], matched_skills=gaps["matched_skills"],
                          missing_skills=gaps["missing_skills"], roadmap_days_tested=[1, 2, 3, 7, 14],
                          exports=exports), indent=2))
    if args.strict and exports != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
