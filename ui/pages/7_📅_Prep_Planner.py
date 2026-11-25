import streamlit as st

from modules.interview_prep_planner import InterviewPrepPlanner
from ui.workflow import require_analysis

st.title("Prep Planner")
state = require_analysis()
with st.form("prep_timing"):
    days = st.number_input("Days available", 1, 90, 7)
    hours = st.number_input("Hours per day", 0.25, 24.0, 2.0, step=0.25)
    if st.form_submit_button("Generate plan"):
        st.session_state.prep_result = InterviewPrepPlanner().generate_plan(
            state["resume"], state["jd"], state["gaps"], days=days, hours_per_day=hours)
        st.session_state.plan_revision = st.session_state.get("plan_revision", 0) + 1
if plan := st.session_state.get("prep_result"):
    st.metric("Total preparation time", f"{plan['total_hours']:g} hours")
    st.subheader("Milestones")
    for item in plan["milestones"]:
        st.checkbox(f"Day {item['day']} · {item['goal']}",
                    key=f"milestone-{st.session_state.plan_revision}-{item['day']}")
    for day in plan["schedule"]:
        with st.expander(f"Day {day['day']} · {day['phase']} · {day['topic']}"):
            for activity in day["activities"]:
                st.write(f"{activity['phase']} · {activity['hours']:.2f} hours")
                for task in activity["tasks"]:
                    st.write(task)
