"""Identify skills, experience requirements and keywords in job descriptions."""
import re

from nlp.keyword_extractor import KeywordExtractor, SkillMatcher
from nlp.preprocessor import normalize

PREFERRED = re.compile(r"\b(?:preferred|nice to have|bonus|desirable|optional|a plus)\b", re.I)
REQUIRED = re.compile(r"\b(?:required|requirements|must have|minimum qualifications|essential)\b", re.I)
YEARS = re.compile(r"\b(\d{1,2})(?:\s*(?:-|–|to)\s*\d{1,2}|\s*\+)?\s*(?:years?|yrs?)\b", re.I)


class JDAnalyzer:
    def __init__(self):
        self.skills = SkillMatcher()
        self.keywords = KeywordExtractor()

    def analyze(self, text: str) -> dict:
        text = normalize(text)
        required, preferred, years = {}, {}, []
        optional_section = False
        title = ""
        for line in text.splitlines():
            heading, colon, body = line.partition(":")
            if not title and colon and heading.strip().casefold() in {"title", "role", "job title", "position"}:
                title = body.strip()
                continue
            heading_type = heading.strip().casefold()
            if heading_type in {"preferred", "preferred qualifications", "preferred skills",
                                 "nice to have", "optional", "requirements", "required",
                                 "required skills", "minimum qualifications", "responsibilities"}:
                optional_section = bool(PREFERRED.search(heading_type))
                line = body
            optional = bool(PREFERRED.search(line)) or (optional_section and not REQUIRED.search(line))
            target = preferred if optional else required
            for values in self.skills.match(line).values():
                target.update(dict.fromkeys(values))
            if not optional:
                years.extend(int(match[1]) for match in YEARS.finditer(line))
        alternatives = []
        for phrase in re.findall(r"[\w+#.]+(?:\s*/\s*[\w+#.]+)+", text):
            group = [skill for values in self.skills.match(phrase).values()
                     for skill in values if skill in required]
            if len(group) > 1 and not any(set(group).intersection(old) for old in alternatives):
                alternatives.append(group)
        return dict(title=title, required_skills=list(required), skill_alternatives=alternatives,
                    preferred_skills=[skill for skill in preferred if skill not in required],
                    min_years_experience=max(years, default=None),
                    keywords=self.keywords.extract_keywords(text), raw_text=text)
