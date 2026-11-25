import streamlit as st

from modules.answer_evaluator import AnswerEvaluator
from modules.qa_generator import QAGenerator
from modules.speech_engine import SpeechEngine
from ui.workflow import require_analysis

st.title("Interview Prep")
state = require_analysis()
questions = QAGenerator().generate(state["resume"], state["jd"], gap_analysis=state["gaps"])
revision = st.session_state.analysis_id
index = st.selectbox("Practice question", range(len(questions)),
                     format_func=lambda i: f"{i + 1}. {questions[i]['category']}", key=f"question-{revision}")
question = questions[index]
key = f"{revision}-{index}"
st.subheader(question["question"])
st.caption(question["tip"])
recording = st.audio_input("Record an answer (optional)", key=f"audio-{key}")
if st.button("Transcribe recording", disabled=recording is None):
    with st.spinner("Transcribing locally…"):
        text, error = SpeechEngine().transcribe(recording.getvalue())
    if error:
        st.warning(error)
    else:
        st.session_state[f"answer-{key}"] = text
answer = st.text_area("Your answer", key=f"answer-{key}", height=180)
if st.button("Score answer", disabled=not answer.strip()):
    st.session_state.interview_result = (key, answer, AnswerEvaluator().evaluate(question, answer))
stored = st.session_state.get("interview_result")
if stored and stored[:2] == (key, answer):
    result = stored[2]
    st.metric("Practice score", f"{result['overall_score']:.1f}/100")
    for metric, score in result["scores"].items():
        st.progress(score / 100, text=f"{metric.replace('_', ' ').title()}: {score:g}/100")
    feedback = result["feedback"] or ["Your answer covered all five scoring criteria."]
    for message in feedback:
        st.write(message)
    if st.button("Play feedback"):
        audio, error = SpeechEngine().synthesize(" ".join(feedback))
        if error:
            st.info(error)
        else:
            st.audio(audio, format="audio/wav")
