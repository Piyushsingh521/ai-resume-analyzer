from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from modules.ocr_engine import OCREngine
from ui.workflow import analyze

st.title("Upload Resume")
upload = st.file_uploader("Resume file", type=["pdf", "docx", "png", "jpg", "jpeg"])
if st.button("Extract text", disabled=upload is None):
    if upload.size > 10 * 1024 * 1024:
        st.error("Choose a file of 10 MB or less.")
    else:
        try:
            with st.spinner("Extracting resume text…"), TemporaryDirectory() as directory:
                path = Path(directory) / ("resume" + Path(upload.name).suffix.lower())
                path.write_bytes(upload.getvalue())
                extracted = OCREngine().extract(path)
            st.session_state.resume_input = extracted["cleaned_text"]
            if not extracted["cleaned_text"]:
                st.warning("No text was extracted. Paste the resume below or try another file.")
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            st.error(f"Could not extract text: {error}")
        except Exception as error:
            st.error(f"Could not read this file ({type(error).__name__}). Try another file or paste the text.")
with st.form("analyze_resume"):
    resume_text = st.text_area("Resume text", key="resume_input", height=240)
    jd_text = st.text_area("Job description", key="jd_input", height=180)
    submitted = st.form_submit_button("Analyze resume")
if submitted:
    if not resume_text.strip() or not jd_text.strip():
        st.warning("Enter both the resume and the job description.")
    else:
        try:
            with st.spinner("Analyzing resume…"):
                result = analyze(resume_text, jd_text)
            st.session_state.analysis = result
            for key in ("interview_result", "resume_exports", "prep_result", "report_pdf"):
                st.session_state.pop(key, None)
            st.session_state.analysis_id = st.session_state.get("analysis_id", 0) + 1
            st.success("Analysis ready. Open ATS Analysis in the sidebar.")
        except (ImportError, OSError, ValueError) as error:
            st.error(f"Could not analyze the resume: {error}")
