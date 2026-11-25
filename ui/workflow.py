"""Shared session workflow and downloads."""
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from modules.ats_scorer import ATSScorer
from modules.gap_analyzer import GapAnalyzer
from modules.jd_analyzer import JDAnalyzer
from modules.perfect_resume_builder import PerfectResumeBuilder
from modules.resume_parser import ResumeParser


@st.cache_resource
def load_models():
    return ResumeParser(), JDAnalyzer(), ATSScorer()


def analyze(resume_text, jd_text):
    parser, analyzer, scorer = load_models()
    resume = parser.parse(resume_text)
    jd = analyzer.analyze(jd_text)
    ats = scorer.score(resume, jd_text, jd_analysis=jd)
    gaps = GapAnalyzer().analyze(resume, jd, ats)
    return dict(resume=resume, jd=jd, ats=ats, gaps=gaps)


def require_analysis():
    if "analysis" not in st.session_state:
        st.info("Open Upload Resume and analyze a resume against a job description first.")
        st.stop()
    return st.session_state.analysis


def resume_files(optimized):
    with TemporaryDirectory() as directory:
        paths = PerfectResumeBuilder(directory).export(optimized)
        return {kind: Path(path).read_bytes() for kind, path in paths.items()}
