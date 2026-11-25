"""Extract resume text from digital documents and scanned pages locally."""
from pathlib import Path
import re
import shutil
import sys
from threading import Lock

import yaml
from nlp.preprocessor import clean_resume_text
from modules.resume_parser import LABEL_BY_HEADING

ROOT = Path(__file__).resolve().parents[1]
TESSERACT_LOCK = Lock()


class OCREngine:
    def __init__(self, tesseract_path=None, dpi=None, *, poppler_path=None, config=None):
        settings = (config if config is not None else yaml.safe_load(
            (ROOT / "config/config.yaml").read_text(encoding="utf-8")))["ocr"]
        self.tesseract_path = tesseract_path or settings["tesseract_path"]
        self.poppler_path = poppler_path or settings.get("poppler_path")
        self.dpi = dpi if dpi is not None else settings["dpi"]
        self.languages = settings["languages"]
        self.threshold = settings.get("min_text_characters", 50)

    def extract(self, file_path) -> dict:
        path = Path(file_path)
        kind = path.suffix.lower().lstrip(".")
        if kind == "pdf":
            raw, pages = self._extract_pdf(path)
        elif kind == "docx":
            raw, pages = self._extract_docx(path), []
        elif kind in {"png", "jpg", "jpeg"}:
            from PIL import Image, ImageOps

            with Image.open(path) as image:
                raw = self._ocr(ImageOps.exif_transpose(image))
            pages = [1]
        else:
            raise ValueError(f"Unsupported resume format: {path.suffix or '(no extension)'}")
        cleaned = "\n".join(re.sub(r"[^\S\n]+", " ", line).strip() for line in raw.splitlines()).strip()
        cleaned = clean_resume_text(re.sub(r"\n{3,}", "\n\n", cleaned), headings=LABEL_BY_HEADING)
        return dict(raw_text=raw, cleaned_text=cleaned, file_type=kind,
                    char_count=len(cleaned), word_count=len(cleaned.split()),
                    line_count=len(cleaned.splitlines()), ocr_pages=pages)

    def _ocr(self, image):
        executable = self.tesseract_path or shutil.which("tesseract")
        if not executable:
            default_windows = Path("C:/Program Files/Tesseract-OCR/tesseract.exe")
            if sys.platform == "win32" and default_windows.is_file():
                executable = str(default_windows)
        if executable:
            try:
                import pytesseract
            except ImportError:
                pass
            else:
                with TESSERACT_LOCK:
                    previous = pytesseract.pytesseract.tesseract_cmd
                    try:
                        pytesseract.pytesseract.tesseract_cmd = executable
                        return pytesseract.image_to_string(image, lang=self.languages, timeout=60)
                    finally:
                        pytesseract.pytesseract.tesseract_cmd = previous
        return self._ocr_embedded(image)

    def _ocr_embedded(self, image):
        local = ROOT / ".venv/ocr"
        if local.is_dir() and str(local) not in sys.path:
            sys.path.append(str(local))
        try:
            from tesserocr import PyTessBaseAPI
        except ImportError as error:
            raise RuntimeError(
                "Image OCR needs Tesseract and pytesseract, or the local tesserocr backend. "
                "See the OCR setup in README.md."
            ) from error
        data = local / "tessdata"
        settings = {"path": str(data)} if data.is_dir() else {}
        try:
            with PyTessBaseAPI(lang=self.languages, **settings) as engine:
                engine.SetImage(image.convert("RGB"))
                return engine.GetUTF8Text()
        except RuntimeError as error:
            raise RuntimeError("Tesseract could not load its language data. Check the OCR setup in README.md.") from error

    def _extract_pdf(self, path):
        import pdfplumber

        with pdfplumber.open(path) as pdf:
            texts = [(page.extract_text() or "") for page in pdf.pages]
            # A short digital page can be valid. OCR it only if it contains an image,
            # or if the page has no text layer at all.
            candidates = [i for i, (page, text) in enumerate(zip(pdf.pages, texts), 1)
                          if not text.strip() or (page.images and len(text.strip()) < self.threshold)]
        if candidates:
            from pdf2image import convert_from_path

            for index in candidates:
                images = convert_from_path(path, dpi=self.dpi, first_page=index,
                                           last_page=index, poppler_path=self.poppler_path, timeout=60)
                for image in images:
                    with image:
                        scanned = self._ocr(image)
                    if len(scanned.strip()) > len(texts[index - 1].strip()):
                        texts[index - 1] = scanned
        return "\n\n".join(texts), candidates

    @staticmethod
    def _extract_docx(path):
        from docx import Document
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        def lines(container):
            for block in container.iter_inner_content():
                if isinstance(block, Paragraph):
                    yield block.text
                elif isinstance(block, Table):
                    for row in block.rows:
                        seen = set()
                        for cell in row.cells:
                            if cell._tc not in seen:
                                seen.add(cell._tc)
                                yield from lines(cell)

        return "\n".join(lines(Document(path)))
