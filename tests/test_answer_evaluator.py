from modules.answer_evaluator import AnswerEvaluator
from modules.qa_generator import QAGenerator
from modules.jd_analyzer import JDAnalyzer
from modules.resume_parser import ResumeParser
from modules.speech_engine import SpeechEngine
from scripts.verify_phase45 import JD, RESUME


def test_answer_scores_and_feedback():
    evaluator = AnswerEvaluator()
    prompt = {"question": "How did you test Python services?"}
    empty = evaluator.evaluate(prompt, "")
    answer = evaluator.evaluate(prompt, "During the release, my task was to test Python services. "
                                "I built a test suite in CI. As a result, it saved 10 hours.")
    assert empty["overall_score"] == 0
    assert len(answer["scores"]) == 5 and answer["scores"]["star_method"] == 100
    assert answer["scores"]["specificity"] > 0 and answer["scores"]["relevance"] > 0
    assert all(0 <= score <= 100 for score in answer["scores"].values())


def test_question_mix_targets_job_and_skill_gap():
    questions = QAGenerator().generate(ResumeParser().parse(RESUME), JDAnalyzer().analyze(JD))
    assert len(questions) == len({q["question"] for q in questions}) == 20
    assert {"Role-Specific", "Behavioral", "Technical", "Gap-Based"} <= {q["category"] for q in questions}
    assert any(q["category"] == "Gap-Based" and q["topic"] == "Docker" for q in questions)


def test_missing_vosk_model_returns_text_fallback(tmp_path):
    text, message = SpeechEngine(tmp_path / "missing").transcribe(b"")
    assert not text and "type your answer" in message
