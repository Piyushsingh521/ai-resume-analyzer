"""Extract structured resume information using local models."""
import re
from collections import defaultdict
from pathlib import Path

import joblib
import yaml

from nlp.keyword_extractor import SkillMatcher
from nlp.preprocessor import clean_resume_text

ROOT = Path(__file__).resolve().parents[1]
HEADINGS = {
    "summary": ("summary", "professional summary", "profile", "career objective", "objective"),
    "experience": ("experience", "work experience", "professional experience", "relevant experience",
                   "leadership experience", "employment", "work history"),
    "education": ("education", "education and honors", "education and honours",
                  "academic background", "academic qualifications", "qualifications",
                  "coursework", "relevant coursework"),
    "skills": ("skills", "technical skills", "skills and abilities", "areas of expertise",
               "core competencies", "tools and technologies"),
    "projects": ("projects", "personal projects", "academic projects", "selected projects"),
    "certifications": ("certifications", "licenses and certifications", "credentials"),
    "awards": ("awards", "honors", "honours", "achievements", "honors and awards"),
    "contact": ("contact", "contact information"),
    "other": ("interests", "hobbies", "languages", "references", "volunteering", "other"),
}
LABEL_BY_HEADING = {heading: label for label, headings in HEADINGS.items() for heading in headings}
EMAIL = re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.I)
PHONE = re.compile(r"(?<![\w\d])(?:\+?\d[ .()-]*|\(\d{2,4}\)[ .-]*)\d(?:[ .()-]*\d){6,13}(?![\w\d])")


class ResumeParser:
    def __init__(self, config=None):
        config = config if config is not None else yaml.safe_load(
            (ROOT / "config/config.yaml").read_text(encoding="utf-8"))
        settings = config["models"]
        self.section_classifier = joblib.load(ROOT / settings["section_classifier"])
        self.skills = SkillMatcher()
        self.ner = None
        try:
            import spacy
            self.ner = spacy.load(settings["spacy_model"])
        except (ImportError, OSError):
            # Contact and section extraction remain usable without the optional NER asset.
            pass

    def parse(self, text: str) -> dict:
        normalized = clean_resume_text(text, headings=LABEL_BY_HEADING)
        sections = self._classify_sections(normalized)
        contact = self._contact(normalized)
        if self.ner is not None:
            header = normalized.partition("\n\n")[0][:500]
            for entity in self.ner(header).ents:
                if entity.label_ == "PERSON" and "\n" not in entity.text:
                    contact["name"] = entity.text.strip()
                    break
        first = normalized.split("\n", 1)[0]
        if not contact["name"] and re.fullmatch(r"[A-Z][a-z]+(?:[ '-][A-Z][a-z]+){1,3}", first):
            if first.casefold() not in LABEL_BY_HEADING and not any(char in first for char in ("@", ":")):
                contact["name"] = first
        experience = []
        for source in sections.get("experience", "").splitlines():
            line = source.strip()
            if not line:
                continue
            header, _, details = line.partition("|")
            match = None if line.startswith("- ") else re.fullmatch(r"(.+?)\s+(?:at|[-–—])\s+(.+)", header.strip(), re.I)
            if match:
                experience.append(dict(title=match[1].strip(), company=match[2].strip(),
                                       text=line, bullets=[]))
            elif details and not line.startswith("- "):
                experience.append(dict(title="", company=header.strip(), text=line, bullets=[]))
            elif experience:
                experience[-1]["bullets"].append(line.removeprefix("- "))
            else:
                experience.append(dict(title="", company="", text="", bullets=[line.removeprefix("- ")]))
        education = [{"text": line} for line in self._lines(sections.get("education", ""))]
        required = ("summary", "experience", "education", "skills", "projects")
        return dict(contact=contact, sections=sections, skills=self.skills.match(normalized),
                    cleaned_text=normalized,
                    experience=experience, education=education, raw_text=text,
                    word_count=len(normalized.split()),
                    completeness=100 * sum(bool(sections.get(label)) for label in required) / len(required),
                    ner_available=self.ner is not None)

    @staticmethod
    def _lines(text):
        return [line.strip(" \t•*-") for line in text.splitlines() if line.strip(" \t•*-")]

    @staticmethod
    def _contact(text):
        def first(pattern):
            match = pattern.search(text)
            return match[0].rstrip(".,;") if match else ""

        return dict(name="", email=first(EMAIL), phone=first(PHONE),
                    linkedin=first(re.compile(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[\w%/-]+", re.I)),
                    github=first(re.compile(r"(?:https?://)?(?:www\.)?github\.com/[\w-]+", re.I)))

    def _classify_sections(self, text):
        sections = defaultdict(list)
        current = None
        pending = []

        def flush():
            if pending:
                block = "\n".join(pending)
                label = current or str(self.section_classifier.predict([block])[0])
                sections[label].append(block)
                pending.clear()

        for line in text.splitlines():
            line = line.strip()
            if not line:
                flush()
                continue
            heading, separator, body = line.partition(":")
            label = LABEL_BY_HEADING.get(re.sub(r"\s*&\s*", " and ", heading.strip().casefold()))
            if label and (separator or not body):
                flush()
                current = label
                if body.strip():
                    pending.append(body.strip())
            else:
                pending.append(line)
        flush()
        return {label: "\n".join(blocks) for label, blocks in sections.items()}
