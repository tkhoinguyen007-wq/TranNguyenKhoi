"""Extract readable text from office/document files using only the Python stdlib.

Supported (text extraction):
- Word: .docx, .docm, .dotx
- Excel: .xlsx, .xlsm
- PowerPoint: .pptx, .pptm
- OpenDocument: .odt, .ods, .odp
- Rich text: .rtf
- E-book: .epub
- Subtitles / misc text handled elsewhere as plain text.

Native Gemini media (sent as binary, not extracted here): PDF, images, audio, video.
"""

from __future__ import annotations

import io
import re
import zipfile
from xml.etree import ElementTree as ET

MAX_ZIP_MEMBER_BYTES = 20 * 1024 * 1024  # guard against zip bombs per member

WORD_EXTENSIONS = (".docx", ".docm", ".dotx")
EXCEL_EXTENSIONS = (".xlsx", ".xlsm")
POWERPOINT_EXTENSIONS = (".pptx", ".pptm")
OPENDOCUMENT_EXTENSIONS = (".odt", ".ods", ".odp")
RTF_EXTENSIONS = (".rtf",)
EPUB_EXTENSIONS = (".epub",)
LEGACY_OFFICE_EXTENSIONS = (".doc", ".xls", ".ppt")

OFFICE_EXTENSIONS = (
    WORD_EXTENSIONS
    + EXCEL_EXTENSIONS
    + POWERPOINT_EXTENSIONS
    + OPENDOCUMENT_EXTENSIONS
    + RTF_EXTENSIONS
    + EPUB_EXTENSIONS
)

_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
_S_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_TEXT_NS = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"
_TABLE_NS = "urn:oasis:names:tc:opendocument:xmlns:table:1.0"


class UnsupportedDocumentError(ValueError):
    """Raised when a document cannot be parsed into text."""


def is_office_document(filename: str | None) -> bool:
    """Return True if the filename has an extension we can extract text from."""
    return bool(filename and filename.lower().endswith(OFFICE_EXTENSIONS))


def is_legacy_office_document(filename: str | None) -> bool:
    """Return True for old binary Office formats (.doc/.xls/.ppt) that are not supported."""
    return bool(filename and filename.lower().endswith(LEGACY_OFFICE_EXTENSIONS))


def _read_member(zf: zipfile.ZipFile, name: str) -> bytes:
    info = zf.getinfo(name)
    if info.file_size > MAX_ZIP_MEMBER_BYTES:
        raise UnsupportedDocumentError(f"Thành phần {name} trong file quá lớn")
    return zf.read(name)


def _natural_key(name: str) -> list[object]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name)]


def _extract_docx(zf: zipfile.ZipFile) -> str:
    parts: list[str] = []
    members = ["word/document.xml"]
    members += sorted(
        (n for n in zf.namelist() if re.match(r"word/(header|footer|footnotes|endnotes)\d*\.xml$", n)),
        key=_natural_key,
    )
    for member in members:
        if member not in zf.namelist():
            continue
        root = ET.fromstring(_read_member(zf, member))
        for para in root.iter(f"{{{_W_NS}}}p"):
            pieces: list[str] = []
            for node in para.iter():
                tag = node.tag
                if tag == f"{{{_W_NS}}}t" and node.text:
                    pieces.append(node.text)
                elif tag == f"{{{_W_NS}}}tab":
                    pieces.append("\t")
                elif tag in (f"{{{_W_NS}}}br", f"{{{_W_NS}}}cr"):
                    pieces.append("\n")
            line = "".join(pieces).strip()
            if line:
                parts.append(line)
    return "\n".join(parts)


def _column_index(cell_ref: str) -> int:
    letters = "".join(ch for ch in cell_ref if ch.isalpha()).upper()
    index = 0
    for ch in letters:
        index = index * 26 + (ord(ch) - 64)
    return max(index - 1, 0)


def _extract_xlsx(zf: zipfile.ZipFile) -> str:
    names = zf.namelist()
    shared: list[str] = []
    if "xl/sharedStrings.xml" in names:
        root = ET.fromstring(_read_member(zf, "xl/sharedStrings.xml"))
        for si in root.iter(f"{{{_S_NS}}}si"):
            shared.append("".join(t.text or "" for t in si.iter(f"{{{_S_NS}}}t")))

    sheet_names: list[str] = []
    if "xl/workbook.xml" in names:
        wb = ET.fromstring(_read_member(zf, "xl/workbook.xml"))
        sheet_names = [s.get("name", "") for s in wb.iter(f"{{{_S_NS}}}sheet")]

    sheet_files = sorted(
        (n for n in names if re.match(r"xl/worksheets/sheet\d+\.xml$", n)), key=_natural_key
    )
    out: list[str] = []
    for idx, sheet_file in enumerate(sheet_files):
        title = sheet_names[idx] if idx < len(sheet_names) and sheet_names[idx] else f"Sheet{idx + 1}"
        out.append(f"## Sheet: {title}")
        root = ET.fromstring(_read_member(zf, sheet_file))
        for row in root.iter(f"{{{_S_NS}}}row"):
            values: dict[int, str] = {}
            for cell in row.iter(f"{{{_S_NS}}}c"):
                ref = cell.get("r", "")
                ctype = cell.get("t", "")
                text = ""
                if ctype == "inlineStr":
                    text = "".join(t.text or "" for t in cell.iter(f"{{{_S_NS}}}t"))
                else:
                    v = cell.find(f"{{{_S_NS}}}v")
                    if v is not None and v.text is not None:
                        if ctype == "s":
                            try:
                                text = shared[int(v.text)]
                            except (ValueError, IndexError):
                                text = v.text
                        elif ctype == "b":
                            text = "TRUE" if v.text == "1" else "FALSE"
                        else:
                            text = v.text
                if text != "":
                    col = _column_index(ref) if ref else len(values)
                    values[col] = text.replace("\n", " ").strip()
            if values:
                max_col = max(values)
                out.append(" | ".join(values.get(i, "") for i in range(max_col + 1)))
    return "\n".join(out)


def _extract_pptx(zf: zipfile.ZipFile) -> str:
    slides = sorted(
        (n for n in zf.namelist() if re.match(r"ppt/slides/slide\d+\.xml$", n)), key=_natural_key
    )
    out: list[str] = []
    for idx, slide in enumerate(slides, start=1):
        root = ET.fromstring(_read_member(zf, slide))
        lines: list[str] = []
        for para in root.iter(f"{{{_A_NS}}}p"):
            line = "".join(t.text or "" for t in para.iter(f"{{{_A_NS}}}t")).strip()
            if line:
                lines.append(line)
        notes_name = f"ppt/notesSlides/notesSlide{idx}.xml"
        if notes_name in zf.namelist():
            notes_root = ET.fromstring(_read_member(zf, notes_name))
            notes = [
                "".join(t.text or "" for t in p.iter(f"{{{_A_NS}}}t")).strip()
                for p in notes_root.iter(f"{{{_A_NS}}}p")
            ]
            notes = [n for n in notes if n and not n.isdigit()]
            if notes:
                lines.append("(Ghi chú: " + " / ".join(notes) + ")")
        if lines:
            out.append(f"## Slide {idx}")
            out.extend(lines)
    return "\n".join(out)


def _extract_opendocument(zf: zipfile.ZipFile) -> str:
    if "content.xml" not in zf.namelist():
        raise UnsupportedDocumentError("Thiếu content.xml trong file OpenDocument")
    root = ET.fromstring(_read_member(zf, "content.xml"))
    out: list[str] = []
    for node in root.iter():
        if node.tag in (f"{{{_TEXT_NS}}}p", f"{{{_TEXT_NS}}}h"):
            line = "".join(node.itertext()).strip()
            if line:
                out.append(line)
        elif node.tag == f"{{{_TABLE_NS}}}table-row":
            cells = ["".join(c.itertext()).strip() for c in node.findall(f"{{{_TABLE_NS}}}table-cell")]
            if any(cells):
                out.append(" | ".join(cells))
    # Remove consecutive duplicates (table cells also contain text:p)
    deduped: list[str] = []
    for line in out:
        if not deduped or deduped[-1] != line:
            deduped.append(line)
    return "\n".join(deduped)


def _extract_epub(zf: zipfile.ZipFile) -> str:
    out: list[str] = []
    pages = sorted(
        (n for n in zf.namelist() if n.lower().endswith((".xhtml", ".html", ".htm"))),
        key=_natural_key,
    )
    for page in pages:
        raw = _read_member(zf, page).decode("utf-8", errors="replace")
        raw = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", raw)
        raw = re.sub(r"(?i)<br\s*/?>|</p>|</h\d>|</li>|</div>", "\n", raw)
        text = re.sub(r"<[^>]+>", "", raw)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n\s*\n+", "\n", text).strip()
        if text:
            out.append(text)
    return "\n\n".join(out)


def _extract_rtf(raw_bytes: bytes) -> str:
    text = raw_bytes.decode("latin-1", errors="replace")

    def _unicode(match: re.Match[str]) -> str:
        code = int(match.group(1))
        if code < 0:
            code += 65536
        try:
            return chr(code)
        except ValueError:
            return ""

    text = re.sub(r"\\u(-?\d+)\??", _unicode, text)
    text = re.sub(
        r"\\'([0-9a-fA-F]{2})",
        lambda m: bytes([int(m.group(1), 16)]).decode("cp1252", errors="replace"),
        text,
    )
    text = re.sub(r"\\(par|line)\b ?", "\n", text)
    text = re.sub(r"\\tab\b ?", "\t", text)
    text = re.sub(r"\{\\\*[^{}]*\}", "", text)
    text = re.sub(r"\\[a-zA-Z]+-?\d* ?", "", text)
    text = text.replace("{", "").replace("}", "").replace("\\", "")
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def extract_document_text(raw_bytes: bytes, filename: str) -> str:
    """Extract plain text from a supported office/document file.

    Raises UnsupportedDocumentError if the file cannot be parsed.
    """
    lower = filename.lower()
    if lower.endswith(RTF_EXTENSIONS):
        return _extract_rtf(raw_bytes)

    try:
        zf = zipfile.ZipFile(io.BytesIO(raw_bytes))
    except zipfile.BadZipFile as exc:
        raise UnsupportedDocumentError("File bị hỏng hoặc không đúng định dạng") from exc

    try:
        with zf:
            if lower.endswith(WORD_EXTENSIONS):
                return _extract_docx(zf)
            if lower.endswith(EXCEL_EXTENSIONS):
                return _extract_xlsx(zf)
            if lower.endswith(POWERPOINT_EXTENSIONS):
                return _extract_pptx(zf)
            if lower.endswith(OPENDOCUMENT_EXTENSIONS):
                return _extract_opendocument(zf)
            if lower.endswith(EPUB_EXTENSIONS):
                return _extract_epub(zf)
    except ET.ParseError as exc:
        raise UnsupportedDocumentError("Không đọc được cấu trúc XML của file") from exc
    except KeyError as exc:
        raise UnsupportedDocumentError("File thiếu thành phần nội dung chính") from exc

    raise UnsupportedDocumentError("Định dạng file chưa được hỗ trợ")
