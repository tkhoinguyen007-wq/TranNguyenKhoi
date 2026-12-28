"""Tests for multi-format attachment extraction (Word, Excel, PowerPoint, ODT, RTF, audio, video)."""

from __future__ import annotations

import io
import zipfile

import pytest

from src.ai_service import AudioInput, GeminiChatService, VideoInput
from src.bot import DiscordGeminiBot
from src.config import BotConfig
from src.file_extract import extract_document_text


def _zip(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return buf.getvalue()


W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
S = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
A = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'


def make_docx() -> bytes:
    return _zip({
        "word/document.xml": (
            f'<w:document {W}><w:body>'
            '<w:p><w:r><w:t>Quy định STAFF</w:t></w:r></w:p>'
            '<w:p><w:r><w:t>Không spam</w:t></w:r><w:r><w:tab/><w:t>phạt 50K</w:t></w:r></w:p>'
            '</w:body></w:document>'
        )
    })


def make_xlsx() -> bytes:
    return _zip({
        "xl/workbook.xml": f'<workbook {S}><sheets><sheet name="Lương"/></sheets></workbook>',
        "xl/sharedStrings.xml": f'<sst {S}><si><t>Tên</t></si><si><t>Điểm</t></si><si><t>Khoi</t></si></sst>',
        "xl/worksheets/sheet1.xml": (
            f'<worksheet {S}><sheetData>'
            '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>'
            '<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>12.5</v></c></row>'
            '</sheetData></worksheet>'
        ),
    })


def make_pptx() -> bytes:
    return _zip({
        "ppt/slides/slide1.xml": f'<p:sld xmlns:p="p" {A}><a:p><a:r><a:t>Sự kiện tháng 1</a:t></a:r></a:p></p:sld>',
        "ppt/slides/slide2.xml": f'<p:sld xmlns:p="p" {A}><a:p><a:r><a:t>Phần thưởng</a:t></a:r></a:p></p:sld>',
    })


def make_odt() -> bytes:
    return _zip({
        "content.xml": (
            '<office:document-content xmlns:office="o" '
            'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">'
            '<text:h>Tiêu đề</text:h><text:p>Nội dung ODT</text:p>'
            '</office:document-content>'
        )
    })


def test_extract_document_text_formats() -> None:
    docx = extract_document_text(make_docx(), "rules.docx")
    assert "Quy định STAFF" in docx and "phạt 50K" in docx

    xlsx = extract_document_text(make_xlsx(), "bang.xlsx")
    assert "## Sheet: Lương" in xlsx
    assert "Tên | Điểm" in xlsx and "Khoi | 12.5" in xlsx

    pptx = extract_document_text(make_pptx(), "slide.pptx")
    assert pptx.index("Sự kiện tháng 1") < pptx.index("Phần thưởng")

    odt = extract_document_text(make_odt(), "doc.odt")
    assert "Tiêu đề" in odt and "Nội dung ODT" in odt

    rtf = extract_document_text(rb"{\rtf1\ansi Xin ch\u224?o\par D\'f2ng 2}", "a.rtf")
    assert "Xin chào" in rtf and "2" in rtf


class FakeAttachment:
    def __init__(self, filename: str, payload: bytes, content_type: str | None = None) -> None:
        self.filename = filename
        self.content_type = content_type
        self._payload = payload
        self.size = len(payload)

    async def read(self) -> bytes:
        return self._payload


@pytest.mark.asyncio
async def test_bot_extracts_office_audio_video_and_reports_unsupported() -> None:
    config = BotConfig(
        discord_token="dummy",
        gemini_api_key=None,
        gemini_model="gemini-3.5-flash-lite",
        fallback_model="gemini-3.1-flash-lite",
        thinking_level="minimal",
        system_instruction="Be helpful.",
        guild_id=None,
        port=8080,
    )
    bot = DiscordGeminiBot(config=config, ai_service=GeminiChatService(api_key=None))
    attachments = [
        FakeAttachment("rules.docx", make_docx()),
        FakeAttachment("bang.xlsx", make_xlsx()),
        FakeAttachment("voice-message.ogg", b"OggS-fake", "audio/ogg"),
        FakeAttachment("clip.mp4", b"mp4-fake", "video/mp4"),
        FakeAttachment("old.doc", b"\xd0\xcf\x11\xe0"),
        FakeAttachment("archive.zip", b"PK"),
    ]
    media, texts = await bot._extract_attachments(attachments, limit=10)

    assert any(isinstance(m, AudioInput) and m.mime_type == "audio/ogg" for m in media)
    assert any(isinstance(m, VideoInput) and m.mime_type == "video/mp4" for m in media)
    joined = "\n".join(texts)
    assert "Quy định STAFF" in joined
    assert "Khoi | 12.5" in joined
    assert "old.doc" in joined and ".docx" in joined
    assert "archive.zip" in joined and "chưa được hỗ trợ" in joined
