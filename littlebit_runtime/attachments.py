"""Read uploaded documents in memory. Images are passed directly to vision models."""

import base64
import io
from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET

MAX_TEXT = 200_000


def extract(body):
    if not isinstance(body, dict) or not isinstance(body.get("name"), str) or not isinstance(body.get("data"), str):
        raise ValueError("Expected a file name and base64 data")
    try:
        raw = base64.b64decode(body["data"], validate=True)
    except ValueError as exc:
        raise ValueError("Invalid file data") from exc
    if not 0 < len(raw) <= 10 * 1024 * 1024:
        raise ValueError("Files must be nonempty and under 10 MB")
    suffix = Path(body["name"]).suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ValueError("PDF support needs pypdf. Rerun setup to install updated dependencies.") from exc
        try:
            reader = PdfReader(io.BytesIO(raw))
            if len(reader.pages) > 100:
                raise ValueError("Attach a PDF with at most 100 pages")
            text = ""
            for page in reader.pages:
                text += (page.extract_text() or "") + "\n"
                if len(text) > MAX_TEXT:
                    raise ValueError("File text exceeds 200,000 characters. Attach a smaller document.")
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("Could not read this PDF. It may be encrypted or damaged.") from exc
    elif suffix == ".docx":
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                info = archive.getinfo("word/document.xml")
                if info.file_size > 4 * 1024 * 1024:
                    raise ValueError("Word document is too large")
                doc = ET.fromstring(archive.read(info))
                ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
                text = "\n".join("".join(p.itertext()) for p in doc.iter(ns + "p"))
        except (KeyError, zipfile.BadZipFile, ET.ParseError) as exc:
            raise ValueError("Could not read this Word document.") from exc
    else:
        try:
            encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
            text = raw.decode(encoding)
        except UnicodeError as exc:
            raise ValueError("Attach an image, PDF, DOCX, or text file such as code, CSV or Markdown.") from exc
        if "\x00" in text:
            raise ValueError("This binary file cannot be read as text.")
    if len(text) > MAX_TEXT:
        raise ValueError("File text exceeds 200,000 characters. Attach a smaller document.")
    if not text.strip():
        raise ValueError("No text found in this file. For a scanned document, attach its pages as images.")
    return {"text": text}
