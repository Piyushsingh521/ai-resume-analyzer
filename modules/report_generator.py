"""Render the candidate's analysis as a local PDF."""
import unicodedata

from modules.export_dependencies import require_export_module


def candidate_report(state, plan=None):
    FPDF = require_export_module("fpdf").FPDF

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    def line(text, size=11):
        pdf.set_font("Helvetica", size=size)
        safe = unicodedata.normalize("NFKD", str(text)).encode("latin-1", "replace").decode("latin-1")
        pdf.multi_cell(0, 6, safe, new_x="LMARGIN", new_y="NEXT")

    ats, gaps = state["ats"], state["gaps"]
    line("Candidate Analysis", 20)
    if role := state["jd"].get("title"):
        line(f"Target role: {role}")
    line(f"Weighted ATS: {ats['final_score']}/100 ({ats['grade']})")
    line(f"Random Forest estimate: {ats['model_score']}/100")
    line(f"Readiness: {gaps['overall_readiness']}/100")
    line("ATS Breakdown", 14)
    for key, value in ats["breakdown"].items():
        line(f"{key.replace('_', ' ').title()}: {value}/100")
    line("Gap Analysis", 14)
    for key in ("matched_skills", "missing_skills", "missing_sections", "keyword_gaps"):
        line(f"{key.replace('_', ' ').title()}: " + (", ".join(gaps[key]) or "None detected"))
    for key, value in gaps["experience_gaps"].items():
        line(f"{key.replace('_', ' ').title()}: {value if value is not None else 'Unavailable'}")
    line("Recommendations", 14)
    for action in gaps["priority_actions"] + [item["action"] for item in ats["recommendations"]]:
        line(f"- {action}")
    if plan:
        line("Preparation Milestones", 14)
        for item in plan["milestones"]:
            line(f"Day {item['day']}: {item['goal']}")
    return bytes(pdf.output())
