from html import escape

import streamlit as st

from modules.perfect_resume_builder import PerfectResumeBuilder, resume_layout
from ui.workflow import require_analysis, resume_files

st.title("Perfect Resume")
state = require_analysis()
optimized = PerfectResumeBuilder().build(state["resume"], state["jd"], state["gaps"])
name, details, sections = resume_layout(optimized)
preview = [f'<div style="text-align:center;font-size:19pt;font-weight:700">{escape(name)}</div>',
           f'<div style="text-align:center;margin-bottom:12pt">{escape(details)}</div>']
for title, lines in sections:
    preview.append(f'<div style="font-weight:700;border-bottom:1px solid #aab2bc;margin-top:8pt">{escape(title)}</div>')
    for bullet, line in lines:
        indent = 'padding-left:14pt;text-indent:-9pt;' if bullet else ''
        prefix = '• ' if bullet else ''
        preview.append(f'<div style="{indent}margin:2pt 0">{prefix}{escape(line)}</div>')
st.markdown('<div style="background:#fff;color:#172236;max-width:8.5in;margin:auto;'
            'padding:0.67in;font:10.5pt Arial,sans-serif;overflow-wrap:anywhere">'
            + ''.join(preview) + '</div>', unsafe_allow_html=True)
if st.button("Prepare downloads"):
    try:
        st.session_state.resume_exports = resume_files(optimized)
    except (ImportError, OSError, ValueError) as error:
        st.error(f"Could not export the resume: {error}")
for kind, data in st.session_state.get("resume_exports", {}).items():
    mime = "application/pdf" if kind == "pdf" else "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    st.download_button(f"Download {kind.upper()}", data, f"perfect_resume.{kind}", mime)
