import fitz, glob
for f in sorted(glob.glob("data/raw/*.pdf")):
    with fitz.open(f) as doc:
        n = doc.page_count
        with_text = sum(1 for p in doc if len(p.get_text("text").strip()) > 50)
        chars = sum(len(p.get_text("text")) for p in doc)
        print(f"{f}: {with_text}/{n} pages with text, {chars} characters")