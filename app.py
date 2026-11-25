"""Local Streamlit entry point."""
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="AI Resume Analyzer", layout="wide")


def home():
    st.title("AI Resume Analyzer")
    st.write("Compare your resume with a job description, revise it using your existing experience, and practice for the interview.")
    st.page_link(pages[1], label="Start with your resume", icon="📄")


labels = ["Upload Resume", "ATS Analysis", "Gap Analysis", "Customize Resume",
          "Perfect Resume", "Interview Prep", "Prep Planner", "Reports"]
pages = [st.Page(home, title="Overview", default=True)]
for number, label in enumerate(labels, 1):
    path = next(Path(__file__).with_name("ui").joinpath("pages").glob(f"{number}_*.py"))
    pages.append(st.Page(path.relative_to(Path(__file__).parent).as_posix(), title=label))
st.navigation(pages).run()
