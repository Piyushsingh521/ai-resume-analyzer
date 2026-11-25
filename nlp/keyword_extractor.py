"""Local TF-IDF and RAKE-style keyword ranking."""
import json
import re
from collections import Counter
from pathlib import Path

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from nlp.preprocessor import normalize, tokenize

ROOT = Path(__file__).resolve().parents[1]
ALIASES = {
    "React": ("React.js", "ReactJS"),
    "Go": ("Golang",),
    "Data structures": ("data structure",),
    "Algorithms": ("algorithm", "algorithm design"),
    "Distributed systems": ("distributed system",),
    "PostgreSQL": ("Postgres",),
    "AWS": ("Amazon Web Services",),
    "Microservices": ("microservice", "micro-service", "micro-services"),
    "Cloud computing": ("cloud compute", "cloud computation"),
    "APIs": ("API",),
    "REST APIs": ("REST API", "RESTful API", "RESTful APIs"),
}
DOMAIN_TERMS = ("APIs", "Latency optimization", "Profiling", "Service level agreements")
ALIASES["Service level agreements"] = ("SLA", "SLAs", "service level agreement")
ALIASES["Latency optimization"] = ("latency optimisation", "latency reduction")
IMPLIES = {
    "aws lambda": {"aws", "cloud computing"},
    "dynamodb": {"aws", "cloud computing"},
    "aws": {"cloud computing"},
    "postgresql": {"sql"},
    "mysql": {"sql"},
    "sqlite": {"sql"},
    "sql server": {"sql"},
}


def skill_covers(evidence, requirement):
    evidence, requirement = evidence.casefold(), requirement.casefold()
    return evidence == requirement or requirement in IMPLIES.get(evidence, set())


def make_vectorizer():
    return TfidfVectorizer(tokenizer=tokenize, token_pattern=None,
                           stop_words=sorted(ENGLISH_STOP_WORDS),
                           ngram_range=(1, 3), sublinear_tf=True)


class SkillMatcher:
    def __init__(self):
        skills = json.loads((ROOT / "data/training/skills_database.json").read_text(encoding="utf-8"))
        skills["technical"].extend(term for term in DOMAIN_TERMS if term not in skills["technical"])
        self.patterns = {
            category: [
                (name, re.compile(
                    r"(?<![\w+#.-])(?:" + "|".join(
                        r"\s+".join(map(re.escape, form.split()))
                        for form in (name, *ALIASES.get(name, ()))
                    ) + ")"
                    + r"(?![\w+#-]|\.\w)",
                    0 if name in {"C", "R", "Go"} else re.IGNORECASE,
                ))
                for name in names
            ] for category, names in skills.items()
        }

    def match(self, text):
        text = normalize(text)
        return {category: [name for name, pattern in entries if pattern.search(text)]
                for category, entries in self.patterns.items()}


class KeywordExtractor:
    def extract_keywords(self, text: str, top_n: int = 20) -> list[str]:
        if top_n <= 0 or not any(word not in ENGLISH_STOP_WORDS for word in tokenize(text)):
            return []
        vectorizer = make_vectorizer()
        weights = vectorizer.fit_transform([text]).toarray()[0]
        terms = vectorizer.get_feature_names_out()
        # RAKE uses word co-occurrence within phrases delimited by stop words.
        phrases = []
        for sentence in re.split(r"[,;:!?\n]|\.(?=\s|$)", normalize(text)):
            phrase = []
            for word in tokenize(sentence) + ["the"]:
                if word in ENGLISH_STOP_WORDS:
                    if phrase:
                        phrases.append(phrase)
                        phrase = []
                else:
                    phrase.append(word)
        frequency = Counter(word for phrase in phrases for word in phrase)
        degree = Counter()
        for phrase in phrases:
            for word in phrase:
                degree[word] += len(phrase)
        rake = {" ".join(p): sum(degree[w] / frequency[w] for w in p) / len(p)
                for p in phrases if len(p) <= 3}
        peak = max(rake.values(), default=1)
        ranked = sorted(zip(terms, weights), key=lambda item: (
            -(item[1] + 0.25 * rake.get(item[0], 0) / peak), item[0]))
        return [str(term) for term, _ in ranked[:top_n]]
