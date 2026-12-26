import io


def read_upload(name, data):
    # returns a list of (name, text) pairs
    lower = name.lower()

    if lower.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append((f"{name} (page {number})", text))
        return pages

    if lower.endswith(".docx"):
        from docx import Document

        doc = Document(io.BytesIO(data))
        lines = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                lines.append(" | ".join(cell.text for cell in row.cells))
        text = "\n".join(lines)
        return [(name, text)] if text.strip() else []

    return [(name, data.decode("utf-8", errors="ignore"))]