from modules.ats_scorer import ATSScorer
from modules.answer_evaluator import AnswerEvaluator
from modules.ats_scorer import METRIC
from modules.gap_analyzer import GapAnalyzer
from modules.interview_prep_planner import InterviewPrepPlanner
from modules.jd_analyzer import JDAnalyzer
from modules.qa_generator import QAGenerator
from modules.resume_parser import ResumeParser
from scripts.verify_ada_exports import JD, RESUME

STRONG = RESUME.replace("UNC Chapel Hill", "UNC Chapel Hill, GPA 3.7") + """Relevant Coursework: Data Structures and Algorithms
Experience
Software Engineering Intern - Amazon | 2024
'+ Reduced API latency by 22% using Java and AWS Lambda through optimi-
zations to request handling.'
Projects
- Built and tested a React.js dashboard backed by PostgreSQL for 40 users.
"""


def test_pdf_style_resume_with_three_roles():
    text = """Ada Lovelace

EDUCATION & HONORS: BS in CS, UNC Chapel Hill, GPA 3.7
RELEVANT COURSEWORK: Data Structures and Algorithms
SKILLS & ABILITIES: Java, Python, AWS, Docker, SQL
RELEVANT EXPERIENCE
Software Engineering Intern - Amazon | 2024
‘+ Reduced API latency by 22% through opti-
zations in AWS (Lambda
DynamoDB).'
WORK EXPERIENCE
Teaching Assistant at UNC | 2023
‘+ Taught 600 students and improved completion to 95%+.
LEADERSHIP EXPERIENCE
Fidelity | Bangalore 2022
+ Built a large-
scale Node
js service in 4 days and reduced startup by 10 seconds.
Projects
- Built a microservice and reduced deployment failures by 15%.
"""
    resume = ResumeParser().parse(text)
    experience = resume["sections"]["experience"]
    assert [job["company"] for job in resume["experience"]] == ["Amazon", "UNC", "Fidelity"]
    assert "optimizations in AWS (Lambda, DynamoDB)." in experience
    assert "large-scale Node.js service" in experience
    assert not any(bullet.endswith("'") for role in resume["experience"] for bullet in role["bullets"])
    assert all(METRIC.search(value) for value in ("22%", "95%+", "4 days", "15%", "600 students", "10 seconds"))
    assert {"Microservices", "Node.js", "Data structures"} <= set(resume["skills"]["technical"])
    jd = JDAnalyzer().analyze(JD + "\nNexacore and Google seek an Associate Engineer.")
    result = ATSScorer().score(resume, jd["raw_text"], jd_analysis=jd)
    assert 75 <= result["final_score"] <= 88, result
    assert result["breakdown"]["quantification"] == 100
    assert result["breakdown"]["action_verbs"] > 0
    gaps = GapAnalyzer().analyze(resume, jd, result)
    assert gaps["keyword_gaps"] == ["distributed systems"]


def test_answer_recognizes_engineering_paraphrases():
    evaluator = AnswerEvaluator()
    prompt = "How would you profile latency, explain trade-offs, and meet an SLA?"
    answer = "I would collect traces, inspect p95 response time, balance cost and throughput, and check service level objectives."
    assert evaluator.evaluate(prompt, answer)["scores"]["relevance"] >= 35
    assert evaluator.evaluate(prompt, "I collect rare stamps.")["scores"]["relevance"] == 0


def test_calibrated_resume_uses_documented_evidence():
    parser, analyzer, scorer = ResumeParser(), JDAnalyzer(), ATSScorer()
    jd = analyzer.analyze(JD)
    resume = parser.parse(STRONG)
    baseline = scorer.score(parser.parse(RESUME), JD, jd_analysis=jd)
    result = scorer.score(resume, JD, jd_analysis=jd)
    assert 75 <= result["final_score"] <= 90, result["breakdown"]
    assert 75 <= result["model_score"] <= 90, result["model_score"]
    assert result["final_score"] - baseline["final_score"] >= 25
    assert result["breakdown"]["keyword_match"] == 75
    gaps = GapAnalyzer().analyze(resume, jd, result)
    assert gaps["missing_skills"] == ["Distributed systems"]
    assert resume["contact"]["name"] == "Ada Lovelace"
    assert resume["experience"][0]["company"] == "Amazon"
    bullet = resume["experience"][0]["bullets"][0]
    assert "optimizations" in bullet and not bullet.endswith("'")
    questions = QAGenerator().generate(resume, jd, gap_analysis=gaps)
    assert any("22%" in q["question"] and "AWS Lambda" in q["question"] for q in questions)
    plan = InterviewPrepPlanner().generate_plan(resume, jd, gaps, days=7)
    assert "partitioning" in plan["schedule"][0]["activities"][0]["tasks"][0]
    assert any("Timed mock prompt:" in task for day in plan["schedule"]
               for item in day["activities"] for task in item["tasks"])


def test_aliases_and_directional_technology_matching():
    resume = ResumeParser().parse("Skills: C/C++, React.js, DynamoDB, Postgres")
    jd = JDAnalyzer().analyze("Required: C, C++, React, AWS, Cloud computing, SQL")
    score = ATSScorer().score(resume, jd["raw_text"], jd_analysis=jd)
    gaps = GapAnalyzer().analyze(resume, jd, score)
    assert set(gaps["matched_skills"]) == {"C", "C++", "React", "AWS", "Cloud computing", "SQL"}
