"""Score answer evidence with transparent, local heuristics."""
import re

from modules.ats_scorer import METRIC
from nlp.preprocessor import tokenize
from nltk.stem import SnowballStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

STEM = SnowballStemmer("english").stem
ENGINEERING_CONCEPTS = {
    "latency": r"latency|response times?|p(?:50|95|99)|slow|performance|bottlenecks?",
    "profiling": r"profil(?:e|es|ed|ing)|trac(?:e|es|ing)|flame graphs?|bottlenecks?",
    "sla": r"slas?|slos?|service.level (?:objectives?|agreements?)|availability targets?|error budgets?",
    "tradeoff": r"trade[- ]?offs?|compromise|pros and cons|balance|trade[- ]?off",
}


def relevance_terms(text):
    terms = {STEM(word) for word in tokenize(text) if word not in ENGLISH_STOP_WORDS
             and not word.isdecimal()}
    terms.update(key for key, pattern in ENGINEERING_CONCEPTS.items()
                 if re.search(rf"\b(?:{pattern})\b", text, re.I))
    return terms

STAR = {
    "Situation": r"\b(during|while working|at the time|our team|we faced|the project|the situation)\b",
    "Task": r"\b(my task|my goal|my responsibility|needed to|asked to|responsible for|objective)\b",
    "Action": r"\b(i (?:built|implemented|designed|created|tested|led|analyzed|developed|decided|documented)|my approach)\b",
    "Result": r"\b(as a result|outcome|resulted in|reduced|increased|improved|saved|achieved)\b",
}


class AnswerEvaluator:
    def evaluate(self, question, answer):
        prompt = question if isinstance(question, str) else question["question"]
        word_count = len(tokenize(answer))
        prompt_terms = relevance_terms(prompt)
        if isinstance(question, dict) and question.get("topic"):
            prompt_terms |= relevance_terms(question["topic"])
        answer_terms = relevance_terms(answer)
        common = len(prompt_terms & answer_terms)
        jaccard = common / max(1, len(prompt_terms | answer_terms))
        coverage = common / max(1, len(prompt_terms))
        star_evidence = [name for name, pattern in STAR.items() if re.search(pattern, answer, re.I)]
        metrics = len({match[0].lower() for match in METRIC.finditer(answer)})
        proper = set(re.findall(r"\b(?:[A-Z][a-z]+(?: [A-Z][a-z]+)+|[A-Z]{2,}|[A-Z][a-z]+[A-Z]\w*)\b", answer))
        hedges = len(re.findall(r"\b(?:maybe|i guess|sort of|kind of|i think|probably)\b", answer, re.I))
        ownership = len(set(re.findall(r"\bi\s+(built|led|delivered|implemented|tested|designed|achieved|decided|developed)\b", answer, re.I)))
        scores = dict(relevance=100 * (0.25 * jaccard + 0.75 * coverage),
                      completeness=min(100, word_count * 2),
                      star_method=25 * len(star_evidence),
                      specificity=min(100, 25 * metrics + 10 * len(proper)),
                      confidence_words=max(0, min(100, 50 + 15 * ownership - 15 * hedges)) if word_count else 0)
        advice = {
            "relevance": "Address the question directly and name the relevant skill or decision.",
            "completeness": "Explain what you did, how you did it, and what happened.",
            "star_method": "Add missing STAR elements: " + ", ".join(k for k in STAR if k not in star_evidence),
            "specificity": "Include verified numbers, named tools, or concrete outcomes.",
            "confidence_words": "State your own contribution clearly and qualify uncertainty where needed.",
        }
        return dict(overall_score=round(sum(scores.values()) / len(scores), 1),
                    scores={key: round(value, 1) for key, value in scores.items()},
                    feedback=[advice[key] for key in scores if scores[key] < 70],
                    word_count=word_count, star_evidence=star_evidence)
