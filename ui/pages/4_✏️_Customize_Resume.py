import streamlit as st

from modules.ats_scorer import METRIC
from modules.perfect_resume_builder import PerfectResumeBuilder
from ui.workflow import require_analysis

st.title("Customize Resume")
state = require_analysis()
optimized = PerfectResumeBuilder().build(state["resume"], state["jd"], state["gaps"])
changes = {entry["original"]: entry["updated"] for entry in optimized["changes"]}
needs_metrics = 0
for section in ("experience", "projects"):
    lines = state["resume"]["sections"].get(section, "").splitlines()
    if lines:
        st.subheader(section.title())
    bullets = [line for line in lines if line.startswith("- ") or line in changes]
    for line in bullets:
        st.text(line)
        if line in changes:
            st.write("Suggested wording")
            st.text(changes[line])
        needs_metrics += not bool(METRIC.search(line))
if needs_metrics:
    st.caption(f"{needs_metrics} reviewed bullets have no measurable result. Where available, add a verified outcome such as time saved or users served.")
if not any(state["resume"]["sections"].get(s) for s in ("experience", "projects")):
    st.info("Add experience or project details to review individual bullets.")
