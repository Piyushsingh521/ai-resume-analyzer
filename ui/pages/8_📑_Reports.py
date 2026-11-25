import streamlit as st

from modules.report_generator import candidate_report
from ui.workflow import require_analysis

st.title("Reports")
state = require_analysis()
st.write("Download the ATS breakdown, skill and experience gaps, and prioritized recommendations as a PDF.")
if st.button("Prepare report"):
    try:
        st.session_state.report_pdf = candidate_report(state, st.session_state.get("prep_result"))
    except (ImportError, OSError, ValueError) as error:
        st.error(f"Could not create the report: {error}")
if data := st.session_state.get("report_pdf"):
    st.download_button("Download candidate analysis", data, "candidate_analysis.pdf", "application/pdf")
