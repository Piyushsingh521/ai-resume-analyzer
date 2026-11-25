"""Reorder and edit existing resume evidence and export it locally."""
import re
import unicodedata
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from modules.export_dependencies import require_export_module
from nlp.keyword_extractor import skill_covers

ROOT = Path(__file__).resolve().parents[1]
ORDER = ("summary", "skills", "experience", "projects", "education", "certifications", "awards", "other")


def resume_layout(resume):
    contact = resume["contact"]
    name = contact.get("name") or "Resume"
    details = " | ".join(contact[key] for key in ("email", "phone", "linkedin", "github") if contact.get(key))
    sections = [(section.upper(), [(line.startswith("- "), line.removeprefix("- "))
                                    for line in body.splitlines() if line.strip()])
                for section in ORDER if (body := resume["sections"].get(section, "").strip())]
    return name, details, sections
REWRITES = (
    (r"helped with", "Assisted with"),
    (r"was responsible for maintaining", "Maintained"),
    (r"was responsible for managing", "Managed"),
    (r"was responsible for testing", "Tested"),
    (r"was involved in", "Contributed to"),
    (r"worked on", "Contributed to"),
)


class PerfectResumeBuilder:
    def __init__(self, output_dir=None, *, font_path=None):
        config = yaml.safe_load((ROOT / "config/config.yaml").read_text(encoding="utf-8"))
        self.output_dir = Path(output_dir) if output_dir is not None else ROOT / config["output"]["directory"]
        if font_path is None:
            for sys_font in (
                Path("C:/Windows/Fonts/arial.ttf"),
                Path("C:/Windows/Fonts/segoeui.ttf"),
                Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            ):
                if sys_font.exists():
                    font_path = sys_font
                    break
        self.font_path = font_path

    def build(self, parsed_resume, jd_analysis, gap_analysis=None):
        desired = {skill.casefold() for skill in jd_analysis["required_skills"]}
        skills = list(dict.fromkeys(skill for group in parsed_resume["skills"].values() for skill in group))
        skills.sort(key=lambda skill: not any(skill_covers(skill, requirement) for requirement in desired))
        sections = dict(parsed_resume["sections"])
        changes = []
        for name in ("experience", "projects"):
            if name not in sections:
                continue
            lines = sections[name].splitlines()
            for index, line in enumerate(lines):
                for pattern, verb in REWRITES:
                    rewritten, count = re.subn(r"^(\s*(?:[-*•]\s*)?)" + pattern + r"\b",
                                               lambda match: match[1] + verb, line, flags=re.I)
                    if count:
                        lines[index] = rewritten
                        changes.append({"original": line, "updated": rewritten})
                        break
            sections[name] = "\n".join(lines)
        # Keep untaxonomized skills and qualifications from the original section.
        original_skills = sections.get("skills", "").strip()
        recognized = ", ".join(skills)
        if recognized:
            pieces = [part.strip() for part in re.split(r"[,;\n]+", original_skills) if part.strip()]
            known = {skill.casefold() for skill in skills}
            unlisted = [part for part in pieces if part.casefold() not in known]
            sections["skills"] = "\n".join([recognized, *unlisted])
        return dict(contact=dict(parsed_resume["contact"]), sections=sections,
                    skills=skills, changes=changes)

    def export(self, resume):
        Document = require_export_module("docx").Document
        FPDF = require_export_module("fpdf").FPDF

        self.output_dir.mkdir(parents=True, exist_ok=True)
        pdf = FPDF()
        pdf.set_margins(17, 17, 17)
        pdf.set_auto_page_break(auto=True, margin=17)
        pdf.add_page()
        font = "Helvetica"
        if self.font_path:
            font = "Resume"
            pdf.add_font(font, fname=str(self.font_path))
            source = Path(self.font_path)
            bold = source.with_name({"arial.ttf": "arialbd.ttf", "segoeui.ttf": "segoeuib.ttf"}
                                    .get(source.name, source.stem + "-Bold" + source.suffix))
            pdf.add_font(font, style="B", fname=str(bold if bold.is_file() else source))
        doc = Document()
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
        from docx.shared import Inches, Pt

        for section in doc.sections:
            section.top_margin = section.bottom_margin = section.left_margin = section.right_margin = Inches(0.67)
        normal = doc.styles["Normal"]
        normal.font.name = "Arial"
        normal.font.size = Pt(10.5)
        normal.paragraph_format.space_after = Pt(3)

        def write(text, *, heading=False, name=False, centered=False, bullet=False):
            paragraph = doc.add_paragraph(style="List Bullet" if bullet else None)
            run = paragraph.add_run(text)
            run.bold = heading or name
            run.font.size = Pt(19 if name else 10.5)
            if centered or name:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if heading:
                paragraph.paragraph_format.keep_with_next = True
                paragraph.paragraph_format.space_before = Pt(7)
                border = OxmlElement("w:pBdr")
                bottom = OxmlElement("w:bottom")
                for key, value in {"val": "single", "sz": "4", "color": "AAB2BC"}.items():
                    bottom.set(qn(f"w:{key}"), value)
                border.append(bottom)
                paragraph._p.get_or_add_pPr().append(border)
                pdf.ln(2)
            pdf.set_font(font, style="B" if heading or name else "", size=19 if name else 10.5)
            if not self.font_path:
                text = text.translate(str.maketrans({
                    "•": "-", "–": "-", "—": "-", "’": "'", "‘": "'",
                    "“": '"', "”": '"', "₹": "INR ", "…": "...", "′": "'",
                    "″": '"', "−": "-", "·": "*"
                }))
                text = unicodedata.normalize("NFKD", text).encode("latin-1", "replace").decode("latin-1")
            if bullet:
                pdf.set_x(pdf.l_margin + 2)
                pdf.cell(4, 5, "\u2022" if self.font_path else "-")
            pdf.multi_cell(0, 7 if name else 5, text, align="C" if centered or name else "L",
                           new_x="LMARGIN", new_y="NEXT")
            if heading:
                pdf.set_draw_color(170, 178, 188)
                pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
                pdf.ln(1)

        name, details, sections = resume_layout(resume)
        write(name, name=True)
        if details:
            write(details, centered=True)
        for title, lines in sections:
            write(title, heading=True)
            for line_bullet, line in lines:
                write(line, bullet=line_bullet)
        pdf_path = self.output_dir / "perfect_resume.pdf"
        docx_path = self.output_dir / "perfect_resume.docx"
        try:
            pdf.output(str(pdf_path))
        except (PermissionError, OSError):
            import time
            pdf_path = self.output_dir / f"perfect_resume_{int(time.time())}.pdf"
            pdf.output(str(pdf_path))

        try:
            doc.save(str(docx_path))
        except (PermissionError, OSError):
            import time
            docx_path = self.output_dir / f"perfect_resume_{int(time.time())}.docx"
            doc.save(str(docx_path))

        return {"pdf": str(pdf_path), "docx": str(docx_path)}
