import streamlit as st

from ui.workflow import require_analysis

st.title("Gap Analysis")
gaps = require_analysis()["gaps"]
st.metric("Overall readiness", f"{gaps['overall_readiness']:.2f}/100")
if gaps["skill_match_rate"] is not None:
    st.progress(gaps["skill_match_rate"] / 100, text=f"Required skill coverage: {gaps['skill_match_rate']:.1f}%")
a, b = st.columns(2)
a.subheader("Missing skills")
a.write(", ".join(gaps["missing_skills"]) or "No required skill gaps detected.")
b.subheader("Matched skills")
b.write(", ".join(gaps["matched_skills"]) or "No required matches detected.")
st.subheader("Resume evidence")
st.write("Missing sections: " + (", ".join(gaps["missing_sections"]) or "None"))
st.write("Keyword gaps: " + (", ".join(gaps["keyword_gaps"]) or "None"))
experience = gaps["experience_gaps"]
st.write(f"Experience alignment: {experience['status'].replace('_', ' ')}")
if experience["required_years"]:
    st.write(f"Required: {experience['required_years']} years. Documented estimate: {experience['estimated_years'] if experience['estimated_years'] is not None else 'unavailable'}.")
for action in gaps["priority_actions"]:
    st.write(action)
