from modules.resume_parser import ResumeParser


def test_parser_preserves_headings_and_skill_boundaries():
    parsed = ResumeParser().parse(
        "dev@example.com\n\nSkills: C++, JavaScript\n\nProjects: Built a tracker"
    )
    assert parsed["contact"]["email"] == "dev@example.com"
    assert parsed["sections"]["projects"] == "Built a tracker"
    assert {"C++", "JavaScript"} <= set(parsed["skills"]["technical"])
    assert {"C", "Java"}.isdisjoint(parsed["skills"]["technical"])


def test_unheaded_resume_uses_trained_classifier():
    assert "other" in ResumeParser().parse("References available upon request.")["sections"]
