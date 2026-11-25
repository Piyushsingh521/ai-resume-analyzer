"""Generate interview questions from documented experience and job requirements."""
import json
from pathlib import Path

from nlp.keyword_extractor import SkillMatcher

ROOT = Path(__file__).resolve().parents[1]


class QAGenerator:
    def __init__(self):
        self.bank = json.loads((ROOT / "data/interview/common_questions.json").read_text(encoding="utf-8"))
        self.matcher = SkillMatcher()

    def generate(self, parsed_resume, jd_analysis, n=20, *, gap_analysis=None):
        role = jd_analysis.get("title") or "this role"
        skills = jd_analysis["required_skills"]
        present = {s.casefold() for group in parsed_resume["skills"].values() for s in group}
        missing = (gap_analysis["missing_skills"] if gap_analysis is not None
                   else [s for s in skills if s.casefold() not in present])
        questions = []

        def add(question, category, tip, topic=""):
            questions.append(dict(question=question, category=category, difficulty="Medium",
                                  tip=tip, topic=topic))

        add(f"Which accomplishment from your resume best prepares you for {role}, and why?",
            "Role-Specific", "Connect a documented accomplishment to the job's responsibilities.", role)
        questions.append(dict(self.bank["Behavioral"][0]))
        for section in ("experience", "projects"):
            for line in parsed_resume["sections"].get(section, "").splitlines():
                claim = line.strip().removeprefix("- ")
                if not claim or not line.lstrip().startswith("- "):
                    continue
                tools = [skill for group in self.matcher.match(claim).values() for skill in group]
                if tools:
                    add(f'Your resume says “{claim.rstrip(".")}.” How did you use {", ".join(tools[:3])}, '
                        "and how did you verify the outcome?",
                        "Resume-Specific", "Explain your contribution, measurement, and tradeoffs.", tools[0])
                    break
        for skill in missing:
            add(f"How would you build and verify a small project using {skill} to prepare for {role}?",
                "Gap-Based", "Describe a learning goal, practice task, and way to verify the result.", skill)
        for skill in skills or [s for group in parsed_resume["skills"].values() for s in group][:3]:
            add(f"What tradeoffs would you consider when using {skill} in a work project?",
                "Technical", "Explain one design choice and how you would test it.", skill)
        if not any(item["category"] == "Technical" for item in questions):
            questions.append(dict(self.bank["Technical"][0]))
        for item in parsed_resume["experience"][:3]:
            if item.get("title") and item.get("company"):
                add(f"What did you personally deliver as {item['title']} at {item['company']}?",
                    "Resume-Specific", "Describe your own contribution and its verified outcome.")
        technical_index = next(i for i, item in enumerate(questions) if item["category"] == "Technical")
        questions.insert(2, questions.pop(technical_index))
        for category in ("Behavioral", "Situational", "Resume-Specific"):
            questions.extend(dict(item) for item in self.bank[category][:8])
        unique = {item["question"]: item for item in questions}
        return list(unique.values())[:max(0, n)]
