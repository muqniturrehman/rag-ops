import re
import fitz  # PyMuPDF

HEADING = re.compile(r"^(?:\d+(?:\.\d+)*\.?\s+)?[A-Z][A-Z &/,\-()]{3,80}$")

def clean(text: str) -> str:
    text = text.replace("­", "")                 # soft hyphens
    text = re.sub(r"-\n(\w)", r"\1", text)      # join words split by hyphen
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def parse_pdf(path: str) -> list[dict]:
    blocks, section = [], "General"
    with fitz.open(path) as doc:
        if doc.page_count == 0:
            raise ValueError("empty PDF")
        for page_no, page in enumerate(doc, start=1):
            text = clean(page.get_text("text"))
            current = []
            for line in text.split("\n"):
                s = line.strip()
                if HEADING.match(s) and len(s.split()) <= 10:
                    if current:
                        blocks.append({"page": page_no, "section": section, "text": "\n".join(current)})
                    section, current = s.title(), []
                else:
                    current.append(line)
            if current:
                blocks.append({"page": page_no, "section": section, "text": "\n".join(current)})
    if not any(b["text"].strip() for b in blocks):
        raise ValueError("no extractable text (scanned PDF?)")
    return blocks