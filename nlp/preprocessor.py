"""Shared English text normalization for local NLP."""
import re
import unicodedata

TOKEN = re.compile(r"(?u)\b\w+(?:[.+#-]+\w+|\+\+|#)*")


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n").replace("\u00ad", "")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(normalize(text).lower())


def clean_resume_text(text: str, *, headings=()) -> str:
    """Join clear PDF continuations while preserving headings and bullet boundaries."""
    text = text.replace("\r\n", "\n").replace("\u00ad\n", "-\n")
    text = normalize(text)
    text = re.sub(r"\bopti-\n[ \t]*(zations?\b)", r"optimi\1", text, flags=re.I)
    compounds = {"large-scale", "real-time", "full-stack", "cross-functional", "end-to-end"}
    text = re.sub(r"\b([a-z]+)-\n[ \t]*([a-z]+)\b",
                  lambda m: "-".join(m.groups()) if "-".join(m.groups()).lower() in compounds
                  else "".join(m.groups()), text, flags=re.I)
    # Some PDF extractors emit isolated word suffixes as a separate line.
    text = re.sub(r"\b(opti|optimi|automa|visuali|normali)\n[ \t]*(zations?\b)",
                  lambda m: ("optimi" if m[1].lower() == "opti" else m[1]) + m[2], text, flags=re.I)
    text = re.sub(r"\b(Node|React|Vue|Next)\.?\n[ \t]*js\b", r"\1.js", text, flags=re.I)
    cleaned = []
    for raw in text.splitlines():
        line = raw.strip().strip("\u201c\u201d\"").strip()
        line = re.sub(r"^['\u2018\u2019]?\+\s*(?=[A-Za-z])", "- ", line)
        line = line.lstrip("'\u2018\u2019").lstrip()
        line = re.sub(r"^[\u2022\u25aa\u2023*]\s*", "- ", line)
        line = re.sub(r"(?<=[\w.!?])[\u2019']$", "", line)
        key = re.sub(r"\s*&\s*", " and ", line.partition(":")[0].casefold())
        boundary = (key in headings or line.isupper() or "|" in line or
                    bool(re.search(r"\b(?:19|20)\d{2}\b", line)) or
                    bool(re.match(r".+?\s(?:at|[-–—])\s.+", line, re.I)) and not line[:1].islower())
        if (line and cleaned and cleaned[-1].startswith("- ") and not line.startswith("- ")
                and not boundary and not cleaned[-1].endswith((".", "!", "?"))
                and ":" not in line):
            open_paren = cleaned[-1].count("(") > cleaned[-1].count(")")
            separator = ", " if open_paren and re.search(r"\w$", cleaned[-1]) and re.match(r"[A-Z]\w+\)", line) else " "
            cleaned[-1] += separator + line
        else:
            cleaned.append(line)
    return "\n".join(cleaned).strip()
