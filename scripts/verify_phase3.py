"""Run from the project root with python -m scripts.verify_phase3."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from modules.jd_analyzer import JDAnalyzer
from modules.ocr_engine import OCREngine
from modules.resume_parser import ResumeParser
from nlp.similarity_engine import SimilarityEngine

SAMPLE = """Jane Smith
jane.smith@example.com

Summary: Backend engineer building Python services.
Skills: Python, SQL, C++, Git
Experience
Developer at Example Systems | 2022-present
Education: Bachelor of Science
Projects: Inventory tracker
"""
JD = """Role: Backend Developer
Requirements: Python, SQL and Docker. 2+ years of experience.
Preferred: Kubernetes.
"""


def write_digital_pdf(path):
    stream = b"BT /F1 18 Tf 35 100 Td (Python resume sample) Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 350 150] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream",
    ]
    pdf = b"%PDF-1.4\n"
    offsets = []
    for index, body in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf += f"{index} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(pdf)
    pdf += b"xref\n0 6\n0000000000 65535 f \n"
    pdf += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    pdf += f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(pdf)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--strict", action="store_true", help="Fail if any optional dependency is missing.")
    options = args.parse_args()
    parser = ResumeParser()
    resume = parser.parse(SAMPLE)
    assert resume["contact"]["email"] == "jane.smith@example.com"
    assert {"Python", "SQL", "C++"} <= set(resume["skills"]["technical"])
    assert "C" not in resume["skills"]["technical"]
    assert resume["experience"][0]["company"] == "Example Systems"
    assert "other" in parser.parse("References available upon request.")["sections"]
    jd = JDAnalyzer().analyze(JD)
    assert set(jd["required_skills"]) == {"Python", "SQL", "Docker"}
    assert jd["preferred_skills"] == ["Kubernetes"] and jd["min_years_experience"] == 2
    engine = SimilarityEngine()
    match = engine.compute_similarity(SAMPLE, JD)
    unrelated = engine.compute_similarity("Pastry baking and culinary decoration", JD)
    assert 0 < match["similarity_score"] < 100 and unrelated["similarity_score"] == 0
    assert engine.compute_similarity(JD, JD)["similarity_score"] == 100
    assert engine.compute_similarity("", "the and")["similarity_score"] == 0
    assert "docker" in dict(match["missing_keywords"])
    assert "python" in dict(match["matched_keywords"])
    status = {}
    if parser.ner is not None:
        assert resume["contact"]["name"] == "Jane Smith", resume["contact"]
        status["spacy_ner"] = "pass"
    else:
        status["spacy_ner"] = "skip: spaCy English model unavailable"
    ocr = OCREngine()
    with TemporaryDirectory() as folder:
        folder = Path(folder)
        pdf = folder / "sample.pdf"
        write_digital_pdf(pdf)
        if importlib.util.find_spec("pdfplumber"):
            result = ocr.extract(pdf)
            assert "Python resume sample" in result["cleaned_text"] and not result["ocr_pages"]
            status["digital_pdf"] = "pass"
        else:
            status["digital_pdf"] = "skip: pdfplumber unavailable"
        if importlib.util.find_spec("docx"):
            from docx import Document

            doc = Document()
            for line in SAMPLE.splitlines():
                doc.add_paragraph(line)
            doc.add_table(rows=1, cols=1).cell(0, 0).text = "GitHub: github.com/example"
            path = folder / "sample.docx"
            doc.save(path)
            extracted = ocr.extract(path)
            contact = parser.parse(extracted["cleaned_text"])["contact"]
            assert contact["email"] == resume["contact"]["email"]
            assert contact["github"] == "github.com/example"
            status["docx"] = "pass"
        else:
            status["docx"] = "skip: python-docx unavailable"
        embedded = (Path(__file__).resolve().parents[1] / ".venv/ocr/tessdata/eng.traineddata").is_file()
        cli_ocr = (ocr.tesseract_path or shutil.which("tesseract")) and importlib.util.find_spec("pytesseract")
        if embedded or cli_ocr or importlib.util.find_spec("tesserocr"):
            from PIL import Image, ImageDraw, ImageFont

            image = Image.new("RGB", (1100, 250), "white")
            ImageDraw.Draw(image).text((50, 65), "Python resume sample", fill="black",
                                       font=ImageFont.load_default(size=65))
            for extension in ("png", "jpg", "jpeg"):
                path = folder / f"scan.{extension}"
                image.save(path)
                assert "python resume sample" in ocr.extract(path)["cleaned_text"].lower()
            status["scanned_images"] = "pass"
            if (status["digital_pdf"] == "pass" and importlib.util.find_spec("pdf2image")
                    and (ocr.poppler_path or shutil.which("pdftoppm"))):
                scan = folder / "scan.pdf"
                image.save(scan, resolution=150)
                scanned = ocr.extract(scan)
                assert scanned["ocr_pages"] == [1]
                assert "python resume sample" in scanned["cleaned_text"].lower()
                status["scanned_pdf"] = "pass"
            else:
                status["scanned_pdf"] = "skip: PDF rasterizer dependencies unavailable"
        else:
            status["scanned_images"] = status["scanned_pdf"] = "skip: no local Tesseract backend available"
    print(json.dumps(dict(checks=status, completeness=resume["completeness"],
                          related_similarity=match["similarity_score"],
                          unrelated_similarity=unrelated["similarity_score"],
                          identical_similarity=100.0), indent=2))
    if options.strict and any(value != "pass" for value in status.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
