import plotly.graph_objects as go
import streamlit as st

from ui.workflow import require_analysis

st.title("ATS Analysis")
analysis = require_analysis()
ats, gaps = analysis["ats"], analysis["gaps"]
a, b, c = st.columns(3)
a.metric("Weighted ATS score", f"{ats['final_score']:.2f}/100")
b.metric("Random Forest estimate", f"{ats['model_score']:.2f}/100",
         help="A separate estimate from a model trained on synthetic examples. It does not determine the grade.")
c.metric("Grade", ats["grade"])
labels = [key.replace("_", " ").title() for key in ats["breakdown"]]
values = list(ats["breakdown"].values())
radar = go.Figure(go.Scatterpolar(r=values + values[:1], theta=labels + labels[:1],
                                  fill="toself", line_color="#536DFE"))
radar.update_layout(
    polar=dict(bgcolor="rgba(0,0,0,0)",
               radialaxis=dict(range=[0, 100], dtick=25,
                               gridcolor="#64748b", linecolor="#64748b"),
               angularaxis=dict(gridcolor="#64748b", linecolor="#64748b")),
    showlegend=False, height=390, margin=dict(l=48, r=48, t=36, b=36))
st.plotly_chart(radar, use_container_width=True)
for column, items in zip(st.columns(3), [list(zip(labels, values))[i::3] for i in range(3)]):
    for label, value in items:
        column.metric(label, f"{value:g}/100")
st.subheader("Prioritized recommendations")
details = {
    "keyword_match": ", ".join(gaps["missing_skills"]),
    "section_completeness": ", ".join(name.title() for name in gaps["missing_sections"]),
}
if evidence := ats.get("evidence"):
    total = evidence["reviewed_lines"]
    details["quantification"] = f"{evidence['quantified_lines']} of {total} reviewed lines include a recognized metric."
    details["action_verbs"] = f"{evidence['action_lines']} of {total} reviewed lines begin with a recognized action verb."
for item in ats["recommendations"]:
    key = item["category"]
    st.markdown(f"**{key.replace('_', ' ').title()}**")
    if detail := details.get(key):
        st.text(detail)
    st.write(item["action"])
