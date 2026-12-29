"""Photos, videos and PDFs a customer sends about a problem.

What a file is comes from its bytes, never from its name or what the browser
says. The name isn't kept: it can hold personal data.
  photo     saved again without its hidden data (which can include where it was
            taken). Only people see it: personal data in a picture can't be
            hidden the way it can in text, so it never goes to a model.
  video     kept as sent, hidden data included. Only people see it.
  document  a PDF. Its text is read here, and has personal data removed
            before the agent sees it.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from PIL import Image, ImageOps
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
MAX_PIXELS = 50_000_000
MAX_SIDE = 2000
MAX_PAGES = 10
MAX_TEXT = 3000
PHOTO_FORMATS = ("JPEG", "PNG", "WEBP")
PHOTO_BRANDS = (b"heic", b"heix", b"mif1", b"msf1", b"avif")  # photos that share the MP4 container


class BadFile(ValueError):
    """The message is safe to show the customer."""


def folder() -> Path:
    path = Path(os.environ.get("SUPPORT_AGENT_FILES") or ROOT / "data" / "uploads")
    path.mkdir(parents=True, exist_ok=True)
    return path


def path_of(file_id: str) -> Path:
    return folder() / uuid.UUID(file_id).hex  # nothing but an id can name a file


def recognise(start: bytes) -> tuple[str, str]:
    """Kind and type, from the first bytes."""
    if start.startswith(b"\xff\xd8\xff"):
        return "photo", "image/jpeg"
    if start.startswith(b"\x89PNG\r\n\x1a\n"):
        return "photo", "image/png"
    if start[:4] == b"RIFF" and start[8:12] == b"WEBP":
        return "photo", "image/webp"
    if start.startswith(b"%PDF-"):
        return "document", "application/pdf"
    if start[4:8] == b"ftyp" and start[8:12] not in PHOTO_BRANDS:
        return "video", "video/quicktime" if start[8:12] == b"qt  " else "video/mp4"
    if start.startswith(b"\x1a\x45\xdf\xa3"):
        return "video", "video/webm"
    raise BadFile("That file type isn't supported. Send a JPG, PNG or WebP photo, an MP4, MOV or WebM video, or a PDF.")


def clean_photo(path: Path) -> str:
    """Save the picture again as a plain JPEG: no location, no camera details,
    nothing hidden in it. Returns its type."""
    try:
        with Image.open(path, formats=PHOTO_FORMATS) as image:
            if image.width * image.height > MAX_PIXELS:
                raise BadFile("That photo is too large. Send one under 50 megapixels.")
            upright = ImageOps.exif_transpose(image).convert("RGB")
            upright.thumbnail((MAX_SIDE, MAX_SIDE))
        # Only the pixels are copied over.
        plain = Image.new("RGB", upright.size)
        plain.paste(upright)
        plain.save(path, "JPEG", quality=85)
    except BadFile:
        raise
    except Exception as err:
        raise BadFile("That photo couldn't be opened. It may be damaged.") from err
    return "image/jpeg"


def check_document(path: Path) -> None:
    try:
        reader = PdfReader(path)
        locked = reader.is_encrypted
        pages = 0 if locked else len(reader.pages)
    except Exception as err:
        raise BadFile("That PDF couldn't be opened. It may be damaged.") from err
    if locked:
        raise BadFile("That PDF has a password. Remove it and send the file again.")
    if not pages:
        raise BadFile("That PDF has no pages.")


def document_text(path: Path) -> str:
    """The first pages' text, or "" for a scan or anything unreadable."""
    try:
        text = ""
        for page in PdfReader(path).pages[:MAX_PAGES]:
            text += " " + page.extract_text()
            if len(text) > MAX_TEXT:
                break
        return " ".join(text.split())[:MAX_TEXT]
    except Exception:
        return ""
