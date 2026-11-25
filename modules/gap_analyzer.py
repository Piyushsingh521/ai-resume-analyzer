"""Compare documented resume evidence with the job requirements."""
import re
from datetime import date

from modules.jd_analyzer import YEARS
from nlp.keyword_extractor import skill_covers

CORE_SECTIONS = ("summary", "experience", "education", "skills", "projects")
DATE_RANGE = re.compile(r"\b((?:19|20)\d{2})\s*(?:[-–—]|to)\s*((?:19|20)\d{2}|present|current)\b", re.I)


def skill_alignment(resume, jd):
    available = {skill.casefold() for group in resume["skills"].values() for skill in group}
    required = jd["required_skills"]
    matched = [skill for skill in required if any(skill_covers(item, skill) for item in available)]
    alternatives = jd.get("skill_alternatives", [])
    satisfied = {skill for group in alternatives if set(group).intersection(matched) for skill in group}
    return matched, [skill for skill in required if skill not in matched and skill not in satisfied]


def skill_coverage(matched, missing, jd):
    groups = jd.get("skill_alternatives", [])
    grouped = {skill for group in groups for skill in group}
    covered = len(set(matched) - grouped) + sum(bool(set(group).intersection(matched)) for group in groups)
    total = len((set(matched) | set(missing)) - grouped) + len(groups)
    return covered / total if total else None


def experience_alignment(resume, jd):
    minimum = jd.get("min_years_experience")
    text = resume["sections"].get("experience", "")
    current = date.today().year
    covered = set()
    for start, end in DATE_RANGE.findall(text):
        finish = int(end) if end.isdigit() else current
        if int(start) <= finish <= current:
            covered.update(range(int(start), finish))
    claimed = max((int(m[1]) for m in YEARS.finditer(resume["sections"].get("summary", ""))
                   if re.match(r"\s+(?:of\s+)?(?:\w+\s+){0,3}experience\b",
                               resume["sections"].get("summary", "")[m.end():], re.I)), default=None)
    estimated = max([len(covered)] + ([claimed] if claimed is not None else []))
    known = bool(covered) or claimed is not None
    status = ("not_specified" if not minimum else "unverified" if not known
              else "meets" if estimated >= minimum else "below")
    return dict(required_years=minimum, estimated_years=estimated if known else None, status=status)


class GapAnalyzer:
    def analyze(self, parsed_resume, jd_analysis, ats_result):
        matched, missing = skill_alignment(parsed_resume, jd_analysis)
        coverage = skill_coverage(matched, missing, jd_analysis)
        skill_rate = 100 * coverage if coverage is not None else None
        sections = [name for name in CORE_SECTIONS if not parsed_resume["sections"].get(name, "").strip()]
        # The JD taxonomy is the allowlist for actionable gaps. Raw n-grams
        # can include employers, recruiting boilerplate and generic job titles.
        keywords = [word.casefold() for word in missing]
        experience = experience_alignment(parsed_resume, jd_analysis)
        measures = [(0.40, ats_result["final_score"]), (0.20, 100 * (1 - len(sections) / len(CORE_SECTIONS)))]
        if skill_rate is not None:
            measures.append((0.30, skill_rate))
        if experience["required_years"]:
            measures.append((0.10, 100 * min(1, (experience["estimated_years"] or 0) / experience["required_years"])))
        actions = []
        if missing:
            actions.append("Prepare evidence or practice for these required skills: " + ", ".join(missing))
        if experience["status"] in {"below", "unverified"}:
            actions.append("Document relevant roles and dates to show the experience you can verify.")
        if sections:
            actions.append("Add these sections where you have relevant material: " + ", ".join(sections))
        if keywords:
            actions.append("Use relevant job terminology only where supported by your experience.")
        return dict(skill_match_rate=round(skill_rate, 2) if skill_rate is not None else None,
                    matched_skills=matched, missing_skills=missing, missing_sections=sections,
                    keyword_gaps=keywords, experience_gaps=experience, priority_actions=actions,
                    overall_readiness=round(sum(weight * score for weight, score in measures)
                                            / sum(weight for weight, _ in measures), 2))
