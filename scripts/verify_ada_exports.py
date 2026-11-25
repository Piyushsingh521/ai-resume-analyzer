"""Verify the Ada sample from parse through ATS and document export."""
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from modules.ats_scorer import ATSScorer
from modules.gap_analyzer import GapAnalyzer
from modules.jd_analyzer import JDAnalyzer
from modules.perfect_resume_builder import PerfectResumeBuilder
from modules.report_generator import candidate_report
from modules.resume_parser import ResumeParser

RESUME = """Ada Lovelace

Education: BS in CS, UNC Chapel Hill
Skills: Java, Python, AWS Lambda, Docker, React, SQL
"""
JD = """Role: Google Software Engineer, University Graduate (2025 Start)
Locations: Bangalore/Hyderabad/Pune/Gurgaon
Requirements: Distributed systems, Python/Java/Go/C++, data structures, algorithms.
"""


def main():
    resume = ResumeParser().parse(RESUME)
    assert resume["sections"]["education"] == "BS in CS, UNC Chapel Hill"
    assert {skill for group in resume["skills"].values() for skill in group} >= {
        "Java", "Python", "AWS Lambda", "Docker", "React", "SQL"
    }
    jd = JDAnalyzer().analyze(JD)
    ats = ATSScorer().score(resume, JD, jd_analysis=jd)
    assert 0 <= ats["final_score"] <= 100 and 0 <= ats["model_score"] <= 100
    gaps = GapAnalyzer().analyze(resume, jd, ats)
    assert set(gaps["matched_skills"]) == {"Java", "Python"}
    assert {s.casefold() for s in gaps["missing_skills"]} == {
        "distributed systems", "data structures", "algorithms"
    }
    # Keep the supplied name even when the optional parser NER model is absent.
    resume["contact"]["name"] = "Ada Lovelace"
    builder = PerfectResumeBuilder()
    optimized = builder.build(resume, jd, gaps)
    state = dict(resume=resume, jd=jd, ats=ats, gaps=gaps)
    for module_name, action in (
        ("docx", lambda: builder.export(optimized)),
        ("fpdf", lambda: builder.export(optimized)),
        ("fpdf", lambda: candidate_report(state)),
    ):
        from importlib import import_module

        def import_or_fail(name):
            if name == module_name:
                raise ModuleNotFoundError(name)
            return import_module(name)

        with patch("modules.export_dependencies.import_module", side_effect=import_or_fail):
            try:
                action()
            except ImportError as error:
                assert "pip install python-docx fpdf2" in str(error)
            else:
                raise AssertionError(f"Expected dependency guidance for {module_name}")

    paths = builder.export(optimized)
    pdf = Path(paths["pdf"])
    docx = Path(paths["docx"])
    assert pdf.read_bytes().startswith(b"%PDF-")
    with ZipFile(docx) as archive:
        document = archive.read("word/document.xml")
        assert b"Ada Lovelace" in document and b"UNC Chapel Hill" in document
    assert candidate_report(state).startswith(b"%PDF-")
    print(f"ATS: {ats['final_score']}; Random Forest: {ats['model_score']}; readiness: {gaps['overall_readiness']}")
    print(f"Matched: {gaps['matched_skills']}; missing: {gaps['missing_skills']}")
    print(f"Verified {docx.name} ({docx.stat().st_size} bytes), {pdf.name} "
          f"({pdf.stat().st_size} bytes), report PDF and missing-dependency guidance.")


if __name__ == "__main__":
    main()

