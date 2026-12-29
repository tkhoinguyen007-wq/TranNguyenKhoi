"""Unit tests for message splitting, GeminiChatService, multimodal images, and health server."""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import TestClient, TestServer

from src.ai_service import (
    DEFAULT_IMAGE_PROMPT,
    DocumentInput,
    GeminiChatService,
    GeminiNotConfiguredError,
    ImageInput,
)
from src.bot import (
    DiscordGeminiBot,
    MAX_IMAGE_BYTES,
    build_stream_preview,
    classify_staff_help_report,
    countdown_step_interval,
    extract_message_knowledge_text,
    format_countdown_seconds,
    format_uptime,
    is_knowledge_manager,
    is_named_knowledge_owner,
    is_trusted_knowledge_bot,
    make_session_key,
    parse_dm_knowledge_command,
    resolve_image_mime_type,
    should_handle_ai_message,
    strip_bot_mention,
)
from src.config import BotConfig
from src.health import create_health_app
from src.knowledge import KnowledgeStore, SkillStore
from src.utils import split_message


class FakeAsyncInteractions:
    """In-memory stub for `client.aio.interactions` supporting sync & streaming."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self._counter = 0

    async def create(self, **kwargs):
        self._counter += 1
        self.calls.append(kwargs)
        interaction_id = f"inter_{self._counter}"
        raw_input = kwargs["input"]
        prompt_summary = (
            raw_input[0]["text"] if isinstance(raw_input, list) else raw_input
        )

        if kwargs.get("stream"):
            async def event_stream():
                yield SimpleNamespace(
                    event_type="interaction.created",
                    interaction=SimpleNamespace(id=interaction_id),
                )
                yield SimpleNamespace(
                    event_type="step.delta",
                    delta=SimpleNamespace(type="thought_summary", text="thinking..."),
                )
                yield SimpleNamespace(
                    event_type="step.delta",
                    delta=SimpleNamespace(type="text", text=f"Stream #{self._counter}: "),
                )
                yield SimpleNamespace(
                    event_type="step.delta",
                    delta=SimpleNamespace(type="text", text=prompt_summary),
                )
                yield SimpleNamespace(
                    event_type="interaction.completed",
                    interaction=SimpleNamespace(id=interaction_id),
                )

            return event_stream()

        return SimpleNamespace(
            id=interaction_id,
            output_text=f"Reply #{self._counter}: {prompt_summary}",
        )


class FakeGenAIClient:
    """Minimal fake matching `client.aio.interactions.create`."""

    def __init__(self) -> None:
        self.aio = SimpleNamespace(interactions=FakeAsyncInteractions())


class FakeAttachment:
    """Minimal stub for `discord.Attachment`."""

    def __init__(
        self,
        *,
        filename: str,
        content_type: str | None,
        payload: bytes,
        size: int | None = None,
    ) -> None:
        self.filename = filename
        self.content_type = content_type
        self._payload = payload
        self.size = len(payload) if size is None else size

    async def read(self) -> bytes:
        return self._payload


def test_split_message_short_and_empty() -> None:
    assert split_message("   ") == []
    assert split_message("Xin chào") == ["Xin chào"]


def test_split_message_long_preserves_words() -> None:
    paragraph = " ".join(["hello"] * 600)
    chunks = split_message(paragraph, max_length=1000)
    assert len(chunks) > 1
    assert all(len(chunk) <= 1000 for chunk in chunks)
    assert " ".join(chunks) == paragraph


def test_strip_bot_mention_handles_nick_and_standard_tags() -> None:
    assert strip_bot_mention("<@123456> hỏi cái này", 123456) == "hỏi cái này"
    assert strip_bot_mention("<@!123456>   hello", 123456) == "hello"
    assert strip_bot_mention("<@123456>", 123456) == ""


def test_resolve_image_mime_type() -> None:
    assert resolve_image_mime_type("image/png; charset=utf-8", "a.bin") == "image/png"
    assert resolve_image_mime_type("image/jpg", "photo.jpg") == "image/jpeg"
    assert resolve_image_mime_type(None, "screenshot.WEBP") == "image/webp"
    assert resolve_image_mime_type("application/pdf", "doc.pdf") is None


def test_format_uptime() -> None:
    start = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    end = start + timedelta(days=1, hours=2, minutes=3, seconds=4)
    assert format_uptime(start, end) == "1d 2h 3m 4s"


def test_build_stream_preview_caps_length() -> None:
    long_text = "word " * 600
    preview = build_stream_preview(long_text, finished=False)
    finished = build_stream_preview(long_text, finished=True)
    assert len(preview) <= 2000
    assert preview.endswith(" ...")
    assert len(finished) <= 1880
    assert not finished.endswith(" ...")


@pytest.mark.asyncio
async def test_gemini_chat_service_stateful_and_reset() -> None:
    fake_client = FakeGenAIClient()
    service = GeminiChatService(
        api_key=None,
        model="gemini-3.5-flash-lite",
        system_instruction="Be helpful.",
        thinking_level="minimal",
        client=fake_client,
    )
    key = make_session_key(10, 20)

    first = await service.ask(key, "Chào bạn")
    second = await service.ask(key, "Tên tôi là An")

    assert first == "Reply #1: Chào bạn"
    assert second == "Reply #2: Tên tôi là An"
    assert fake_client.aio.interactions.calls[0]["system_instruction"] == "Be helpful."
    assert fake_client.aio.interactions.calls[0]["generation_config"] == {"thinking_level": "minimal"}
    assert "previous_interaction_id" not in fake_client.aio.interactions.calls[0]
    assert fake_client.aio.interactions.calls[1]["system_instruction"] == "Be helpful."
    assert fake_client.aio.interactions.calls[1]["previous_interaction_id"] == "inter_1"
    assert service.active_session_count() == 1

    assert service.reset_session(key) is True
    assert service.reset_session(key) is False
    assert service.active_session_count() == 0

    await service.ask(key, "Câu mới")
    assert "previous_interaction_id" not in fake_client.aio.interactions.calls[2]


@pytest.mark.asyncio
async def test_gemini_chat_service_multimodal_images_and_default_prompt() -> None:
    fake_client = FakeGenAIClient()
    service = GeminiChatService(
        api_key=None,
        model="gemini-3.5-flash-lite",
        thinking_level="minimal",
        client=fake_client,
    )
    img = ImageInput.from_bytes(b"png-bytes", "image/png")

    chunks = [chunk async for chunk in service.stream_ask("img:1", "", images=[img])]
    assert "".join(chunks) == f"Stream #1: {DEFAULT_IMAGE_PROMPT}"

    sent_input = fake_client.aio.interactions.calls[0]["input"]
    assert isinstance(sent_input, list)
    assert sent_input[0] == {"type": "text", "text": DEFAULT_IMAGE_PROMPT}
    assert sent_input[1] == {
        "type": "image",
        "data": base64.b64encode(b"png-bytes").decode("ascii"),
        "mime_type": "image/png",
    }


@pytest.mark.asyncio
async def test_bot_collect_message_images_reads_message_and_reply() -> None:
    config = BotConfig(
        discord_token="dummy",
        gemini_api_key=None,
        gemini_model="gemini-3.5-flash-lite",
        fallback_model="gemini-3.5-flash-lite",
        thinking_level="minimal",
        system_instruction="Be helpful.",
        guild_id=None,
        port=8080,
    )
    bot = DiscordGeminiBot(config=config, ai_service=GeminiChatService(api_key=None))

    replied_msg = SimpleNamespace(
        attachments=[
            FakeAttachment(filename="ref.jpg", content_type="image/jpeg", payload=b"ref-img"),
            FakeAttachment(filename="notes.txt", content_type="text/plain", payload=b"ignore"),
        ]
    )
    async def fetch_message(_msg_id: int):
        return replied_msg

    msg = SimpleNamespace(
        attachments=[
            FakeAttachment(filename="own.png", content_type="image/png", payload=b"own-img"),
            FakeAttachment(
                filename="too_big.png",
                content_type="image/png",
                payload=b"x",
                size=MAX_IMAGE_BYTES + 1,
            ),
        ],
        reference=SimpleNamespace(message_id=555, resolved=None),
        channel=SimpleNamespace(fetch_message=fetch_message),
    )

    collected, text_blocks = await bot._collect_message_attachments(msg)
    assert len(collected) == 2
    assert len(text_blocks) == 2
    assert "too_big.png" in text_blocks[0] and "vượt quá giới hạn" in text_blocks[0]
    assert "ignore" in text_blocks[1]
    assert collected[0].mime_type == "image/png"
    assert base64.b64decode(collected[0].data_base64) == b"own-img"
    assert collected[1].mime_type == "image/jpeg"
    assert base64.b64decode(collected[1].data_base64) == b"ref-img"


@pytest.mark.asyncio
async def test_bot_collect_pdf_and_text_attachments_and_url_context() -> None:
    fake_client = FakeGenAIClient()
    config = BotConfig(
        discord_token="dummy",
        gemini_api_key=None,
        gemini_model="gemini-3.5-flash-lite",
        fallback_model="gemini-3.5-flash-lite",
        thinking_level="minimal",
        system_instruction="Be helpful.",
        guild_id=None,
        port=8080,
    )
    service = GeminiChatService(
        api_key=None,
        model=config.gemini_model,
        thinking_level=config.thinking_level,
        client=fake_client,
    )
    bot = DiscordGeminiBot(config=config, ai_service=service)

    msg = SimpleNamespace(
        attachments=[
            FakeAttachment(filename="guide.pdf", content_type="application/pdf", payload=b"%PDF-1.4"),
            FakeAttachment(filename="notes.txt", content_type="text/plain", payload=b"Xin chao file"),
        ],
        reference=None,
        channel=SimpleNamespace(),
    )
    media, text_blocks = await bot._collect_message_attachments(msg)
    assert len(media) == 1
    assert isinstance(media[0], DocumentInput)
    assert media[0].block_type == "document"
    assert media[0].mime_type == "application/pdf"
    assert len(text_blocks) == 1
    assert "Xin chao file" in text_blocks[0]

    await service.ask("url:1", "Tom tat trang https://example.com/bai-viet giup minh")
    call_kwargs = fake_client.aio.interactions.calls[0]
    assert call_kwargs["tools"] == [{"type": "url_context"}]


@pytest.mark.asyncio
async def test_bot_stream_reply_edits_initial_and_sends_final_chunks() -> None:
    fake_client = FakeGenAIClient()
    config = BotConfig(
        discord_token="dummy",
        gemini_api_key=None,
        gemini_model="gemini-3.5-flash-lite",
        fallback_model="gemini-3.5-flash-lite",
        thinking_level="minimal",
        system_instruction="Be helpful.",
        guild_id=None,
        port=8080,
    )
    service = GeminiChatService(
        api_key=None,
        model=config.gemini_model,
        system_instruction=config.system_instruction,
        thinking_level=config.thinking_level,
        client=fake_client,
    )
    bot = DiscordGeminiBot(config=config, ai_service=service)

    events: list[tuple[str, str]] = []

    async def send_initial(text: str):
        events.append(("initial", text))
        return "msg-1"

    async def edit_message(msg, text: str):
        assert msg == "msg-1"
        events.append(("edit", text))

    async def send_extra(text: str):
        events.append(("extra", text))

    await bot._stream_reply(
        session_key="1:2",
        prompt="Test",
        send_initial=send_initial,
        edit_message=edit_message,
        send_extra=send_extra,
    )

    assert events[0][0] == "initial"
    assert events[-1] == ("edit", "Stream #1: Test")


@pytest.mark.asyncio
async def test_gemini_chat_service_falls_back_on_primary_error() -> None:
    class FailingPrimaryInteractions:
        def __init__(self) -> None:
            self.models_tried: list[str] = []

        async def create(self, **kwargs):
            self.models_tried.append(kwargs["model"])
            if kwargs["model"] == "gemini-4-hydrogen":
                raise TimeoutError("simulated timeout")

            async def ok_stream():
                yield SimpleNamespace(
                    event_type="step.delta",
                    delta=SimpleNamespace(type="text", text="Fallback OK"),
                )

            return ok_stream()

    failing_interactions = FailingPrimaryInteractions()
    client = SimpleNamespace(aio=SimpleNamespace(interactions=failing_interactions))
    service = GeminiChatService(
        api_key=None,
        model="gemini-4-hydrogen",
        fallback_model="gemini-3.5-flash-lite",
        thinking_level="low",
        client=client,
    )

    chunks = [chunk async for chunk in service.stream_ask("fb:1", "hello")]
    assert "".join(chunks) == "Fallback OK"
    assert failing_interactions.models_tried == ["gemini-4-hydrogen", "gemini-3.5-flash-lite"]


@pytest.mark.asyncio
async def test_gemini_chat_service_three_tier_fallback_and_primary_timeout() -> None:
    import asyncio

    class ThreeTierInteractions:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str | None]] = []

        async def create(self, **kwargs):
            model = kwargs["model"]
            thinking = (kwargs.get("generation_config") or {}).get("thinking_level")
            self.calls.append((model, thinking))
            if model == "gemini-3.8-flash":
                await asyncio.sleep(0.2)
            if model == "gemini-3.5-flash-lite":
                raise RuntimeError("429 quota exceeded")

            async def ok_stream():
                yield SimpleNamespace(
                    event_type="step.delta",
                    delta=SimpleNamespace(type="text", text="Tier 3 OK"),
                )

            return ok_stream()

    tier_interactions = ThreeTierInteractions()
    client = SimpleNamespace(aio=SimpleNamespace(interactions=tier_interactions))
    service = GeminiChatService(
        api_key=None,
        model="gemini-3.8-flash",
        fallback_models=("gemini-3.5-flash-lite", "gemini-3.1-flash-lite"),
        thinking_level="low",
        primary_timeout=0.05,
        request_timeout=2.0,
        client=client,
    )

    chunks = [chunk async for chunk in service.stream_ask("fb3:1", "hello")]
    assert "".join(chunks) == "Tier 3 OK"
    assert tier_interactions.calls == [
        ("gemini-3.8-flash", "low"),
        ("gemini-3.5-flash-lite", "minimal"),
        ("gemini-3.1-flash-lite", "minimal"),
    ]

    cfg = BotConfig(
        discord_token="dummy",
        gemini_api_key=None,
        gemini_model="gemini-3.8-flash",
        fallback_model="gemini-3.5-flash-lite",
        secondary_fallback_model="gemini-3.1-flash-lite",
        thinking_level="low",
        system_instruction="Be helpful.",
        guild_id=None,
        port=8080,
    )
    assert cfg.all_fallback_models == ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")


@pytest.mark.asyncio
async def test_gemini_chat_service_raises_when_unconfigured() -> None:
    service = GeminiChatService(api_key=None)
    assert service.is_configured is False
    with pytest.raises(GeminiNotConfiguredError):
        await service.ask("1:2", "hello")


@pytest.mark.asyncio
async def test_knowledge_store_persists_and_injects_into_gemini(tmp_path) -> None:
    store_path = tmp_path / "knowledge.json"
    store = KnowledgeStore(file_path=store_path)
    entry = await store.add("Shop mở cửa từ 8h đến 22h mỗi ngày.", author="_ngkhoi.9999")
    await store.add("Không nhận giao dịch ngoài server.", author="ModA")

    reloaded = KnowledgeStore(file_path=store_path)
    entries = reloaded.list_entries()
    assert len(entries) == 2
    assert entries[0].id == entry.id
    assert "8h đến 22h" in reloaded.build_prompt_section()

    fake_client = FakeGenAIClient()
    service = GeminiChatService(
        api_key=None,
        model="gemini-3.5-flash-lite",
        system_instruction="Base prompt.",
        thinking_level="minimal",
        knowledge_provider=reloaded.build_prompt_section,
        client=fake_client,
    )
    await service.ask("k:1", "Mấy giờ mở cửa?")
    sent_instruction = fake_client.aio.interactions.calls[0]["system_instruction"]
    assert "Base prompt." in sent_instruction
    assert "Shop mở cửa từ 8h đến 22h mỗi ngày." in sent_instruction

    removed = await reloaded.remove(1)
    assert removed is not None
    assert len(reloaded.list_entries()) == 1
    assert await reloaded.clear() == 1
    assert reloaded.build_prompt_section() == ""

    url_store = KnowledgeStore(
        file_path=tmp_path / "url_knowledge.json",
        gist_id="https://gist.github.com/tkhoinguyen007-wq/abc123def456/",
        github_token="ghp_testtoken",
    )
    assert url_store.gist_id == "abc123def456"
    assert url_store.cloud_backup_enabled is True


def test_is_knowledge_manager_role_and_username() -> None:
    config = BotConfig(
        discord_token="dummy",
        gemini_api_key=None,
        gemini_model="gemini-3.5-flash-lite",
        fallback_model="gemini-3.5-flash-lite",
        thinking_level="minimal",
        system_instruction="Be helpful.",
        guild_id=None,
        port=8080,
    )

    owner = SimpleNamespace(name="_ngkhoi.9999", display_name="Khoi", roles=[])
    manager_member = SimpleNamespace(
        name="someone_else",
        display_name="Someone",
        roles=[SimpleNamespace(name="  Manager Department ")],
    )
    impersonator = SimpleNamespace(
        name="random_user",
        display_name="_ngkhoi.9999",
        roles=[SimpleNamespace(name="Member")],
    )
    dm_stranger = SimpleNamespace(name="stranger", display_name="Stranger")

    assert is_knowledge_manager(owner, config) is True
    assert is_named_knowledge_owner(owner, config) is True
    assert is_knowledge_manager(manager_member, config) is True
    assert is_named_knowledge_owner(manager_member, config) is False
    assert is_knowledge_manager(impersonator, config) is False
    assert is_knowledge_manager(dm_stranger, config) is False

    trusted_bot = SimpleNamespace(
        id=999888, name="STAFF BOT", discriminator="3766", bot=True
    )
    other_bot = SimpleNamespace(
        id=111222, name="AI STAFF", discriminator="0431", bot=True
    )
    human_fake = SimpleNamespace(
        id=333444, name="STAFF BOT", discriminator="3766", bot=False
    )
    assert is_trusted_knowledge_bot(trusted_bot, config) is True
    assert is_trusted_knowledge_bot(other_bot, config) is False
    assert is_trusted_knowledge_bot(human_fake, config) is False


def test_extract_message_knowledge_text_reads_content_and_embeds() -> None:
    msg = SimpleNamespace(
        content="Thông báo mới:",
        embeds=[
            SimpleNamespace(
                title="Lịch sự kiện",
                description="Bắt đầu lúc 20:00",
                fields=[SimpleNamespace(name="Địa điểm", value="Sảnh chính")],
            )
        ],
    )
    extracted = extract_message_knowledge_text(msg)
    assert "Thông báo mới:" in extracted
    assert "Lịch sự kiện" in extracted
    assert "Bắt đầu lúc 20:00" in extracted
    assert "Địa điểm: Sảnh chính" in extracted


def test_parse_dm_knowledge_command() -> None:
    assert parse_dm_knowledge_command("dạy: Giá vé VIP là 50k") == ("add", "Giá vé VIP là 50k")
    assert parse_dm_knowledge_command("Nhớ: Link web là example.com") == (
        "add",
        "Link web là example.com",
    )
    assert parse_dm_knowledge_command("cập nhật: Bảo trì lúc 2h sáng") == (
        "add",
        "Bảo trì lúc 2h sáng",
    )
    assert parse_dm_knowledge_command("!teach Quy định mới") == ("add", "Quy định mới")
    assert parse_dm_knowledge_command("xem kiến thức") == ("list", "")
    assert parse_dm_knowledge_command("!knowledge") == ("list", "")
    assert parse_dm_knowledge_command("quên: 2") == ("remove", "2")
    assert parse_dm_knowledge_command("!forget all") == ("remove", "all")
    assert parse_dm_knowledge_command("Hôm nay trời đẹp quá") is None


@pytest.mark.asyncio
async def test_bot_execute_knowledge_command(tmp_path) -> None:
    config = BotConfig(
        discord_token="dummy",
        gemini_api_key=None,
        gemini_model="gemini-3.5-flash-lite",
        fallback_model="gemini-3.5-flash-lite",
        thinking_level="minimal",
        system_instruction="Be helpful.",
        guild_id=None,
        port=8080,
        knowledge_file=tmp_path / "bot_knowledge.json",
    )
    bot = DiscordGeminiBot(config=config)

    add_msg = await bot._execute_knowledge_command("add", "Luật 1: Tôn trọng nhau", author="_ngkhoi.9999")
    assert "#1" in add_msg
    list_msg = await bot._execute_knowledge_command("list", "", author="_ngkhoi.9999")
    assert "Luật 1: Tôn trọng nhau" in list_msg
    reject_all_msg = await bot._execute_knowledge_command("remove", "all", author="_ngkhoi.9999")
    assert "ID không hợp lệ" in reject_all_msg
    assert len(bot.knowledge_store.list_entries()) == 1
    del_msg = await bot._execute_knowledge_command("remove", "1", author="_ngkhoi.9999")
    assert "Đã xóa kiến thức" in del_msg


@pytest.mark.asyncio
async def test_skill_store_limits_prompt_order_and_commands(tmp_path) -> None:
    skill_store = SkillStore(
        file_path=tmp_path / "skills.json",
        gist_id="abc123",
        github_token="ghp_test",
        max_skills=2,
        max_chars=80,
    )
    assert skill_store.gist_filename == "discord_bot_skills.json"

    s1 = await skill_store.add("Khi tra số help, luôn trình bày dạng bảng ngắn gọn.", author="_ngkhoi.9999")
    assert s1.id == 1

    long_skill = "A" * 120
    s2 = await skill_store.add(long_skill, author="ModA")
    assert len(s2.content) == 80
    assert s2.content.endswith("…")

    with pytest.raises(ValueError, match="giới hạn tối đa"):
        await skill_store.add("Kỹ năng thứ 3 vượt giới hạn", author="_ngkhoi.9999")

    knowledge_store = KnowledgeStore(file_path=tmp_path / "knowledge.json")
    await knowledge_store.add("Vo Tien: 35 help tháng 12", author="STAFF BOT")

    fake_client = FakeGenAIClient()
    service = GeminiChatService(
        api_key=None,
        model="gemini-3.5-flash-lite",
        system_instruction="Base prompt.",
        thinking_level="minimal",
        knowledge_provider=knowledge_store.build_prompt_section,
        skill_provider=skill_store.build_prompt_section,
        client=fake_client,
    )
    await service.ask("sk:1", "Vo Tien có bao nhiêu help?")
    sent_instruction = fake_client.aio.interactions.calls[0]["system_instruction"]
    assert "[KỸ NĂNG & QUY TẮC BẮT BUỘC — ƯU TIÊN CAO NHẤT]" in sent_instruction
    assert "[KIẾN THỨC & TÀI LIỆU THAM KHẢO TỪ NGƯỜI QUẢN LÝ]" in sent_instruction
    assert sent_instruction.index("[KIẾN THỨC & TÀI LIỆU THAM KHẢO TỪ NGƯỜI QUẢN LÝ]") < sent_instruction.index(
        "[KỸ NĂNG & QUY TẮC BẮT BUỘC — ƯU TIÊN CAO NHẤT]"
    )
    assert service.active_session_count() == 1

    config = BotConfig(
        discord_token="dummy",
        gemini_api_key=None,
        gemini_model="gemini-3.5-flash-lite",
        fallback_model="gemini-3.1-flash-lite",
        thinking_level="low",
        system_instruction="Be helpful.",
        guild_id=None,
        port=8080,
        knowledge_file=tmp_path / "bot_k.json",
        skill_file=tmp_path / "bot_s.json",
    )
    bot = DiscordGeminiBot(config=config, ai_service=service)
    add_res = await bot._execute_skill_command(
        "add", "Luôn trả lời ngắn gọn dưới 5 dòng.", author="_ngkhoi.9999"
    )
    assert service.active_session_count() == 0
    assert "kỹ năng **#1**" in add_res
    assert "discord_bot_skills.json" in add_res
    list_res = await bot._execute_skill_command("list", "", author="_ngkhoi.9999")
    assert "Luôn trả lời ngắn gọn dưới 5 dòng." in list_res
    reject_all = await bot._execute_skill_command("remove", "all", author="_ngkhoi.9999")
    assert "ID không hợp lệ" in reject_all
    rm_res = await bot._execute_skill_command("remove", "1", author="_ngkhoi.9999")
    assert "Đã xóa kỹ năng **#1**" in rm_res


def test_should_handle_ai_message_fixed_channel_and_slash_commands() -> None:
    fixed_channel_id = 1573406966771097700
    second_channel_id = 1587169679833698396
    assert (
        should_handle_ai_message(
            channel_id=fixed_channel_id,
            is_dm=False,
            is_mentioned=False,
            ai_chat_channel_id=fixed_channel_id,
        )
        is True
    )
    assert (
        should_handle_ai_message(
            channel_id=second_channel_id,
            is_dm=False,
            is_mentioned=False,
            ai_chat_channel_ids=(fixed_channel_id, second_channel_id),
        )
        is True
    )
    assert (
        should_handle_ai_message(
            channel_id=999999,
            is_dm=False,
            is_mentioned=True,
            ai_chat_channel_ids=(fixed_channel_id, second_channel_id),
        )
        is False
    )
    assert (
        should_handle_ai_message(
            channel_id=111111,
            is_dm=True,
            is_mentioned=False,
            ai_chat_channel_id=fixed_channel_id,
        )
        is True
    )

    config = BotConfig(
        discord_token="dummy",
        gemini_api_key=None,
        gemini_model="gemini-3.5-flash-lite",
        fallback_model="gemini-3.5-flash-lite",
        thinking_level="minimal",
        system_instruction="Be helpful.",
        guild_id=None,
        port=8080,
        ai_chat_channel_id=fixed_channel_id,
    )
    bot = DiscordGeminiBot(config=config, ai_service=GeminiChatService(api_key=None))
    bot._register_commands()
    command_names = {cmd.name for cmd in bot.tree.get_commands()}
    assert "ask" not in command_names
    assert "time" not in command_names
    assert {"ping", "api", "thithu", "clear", "info", "thi", "teach", "knowledge", "forget", "teachskill", "skills", "forgetskill", "reset", "help", "sukien", "nopanh", "setdiem", "xemnhiemvu", "trogiupsukien", "xemtop", "phanthuong"}.issubset(
        command_names
    )
    assert format_countdown_seconds(10) == "⏳ Đếm ngược: **10 giây**"
    assert format_countdown_seconds(0) == "⏰ Hết giờ !"
    assert countdown_step_interval(5) == 1
    assert countdown_step_interval(30) == 2
    assert countdown_step_interval(120) == 5


@pytest.mark.asyncio
async def test_backfill_knowledge_channel_restores_valid_entries(tmp_path) -> None:
    from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch
    import discord

    config = BotConfig(
        discord_token="dummy",
        gemini_api_key=None,
        gemini_model="gemini-3.5-flash-lite",
        fallback_model="gemini-3.5-flash-lite",
        thinking_level="minimal",
        system_instruction="Be helpful.",
        guild_id=None,
        port=8080,
        knowledge_channel_id=1572937441453539338,
        knowledge_file=tmp_path / "backfill.json",
    )
    bot = DiscordGeminiBot(config=config, ai_service=GeminiChatService(api_key=None))
    bot_user = MagicMock(id=999999)
    bot_user.mentioned_in = lambda msg: "<@999999>" in (getattr(msg, "content", "") or "")

    messages = [
        SimpleNamespace(
            author=SimpleNamespace(id=10, name="STAFF BOT", discriminator="3766", bot=True),
            type=discord.MessageType.default,
            content="Tin nhắn STAFF BOT không tag bot không được tự lưu",
            embeds=[],
            mention_everyone=False,
        ),
        SimpleNamespace(
            author=SimpleNamespace(id=10, name="STAFF BOT", discriminator="3766", bot=True),
            type=discord.MessageType.default,
            content="<@999999> KPI mỗi ngày là 50 điểm.",
            embeds=[],
            mention_everyone=False,
        ),
        SimpleNamespace(
            author=SimpleNamespace(id=11, name="_ngkhoi.9999", bot=False, roles=[]),
            type=discord.MessageType.default,
            content="Tin nhắn bình thường không tag bot không được tự lưu",
            embeds=[],
            mention_everyone=False,
        ),
        SimpleNamespace(
            author=SimpleNamespace(id=11, name="_ngkhoi.9999", bot=False, roles=[]),
            type=discord.MessageType.default,
            content="<@999999> dạy: Thứ 7 có sự kiện lúc 20h.",
            embeds=[],
            mention_everyone=False,
        ),
        SimpleNamespace(
            author=SimpleNamespace(id=11, name="_ngkhoi.9999", bot=False, roles=[]),
            type=discord.MessageType.default,
            content="<@999999> xem kiến thức",
            embeds=[],
            mention_everyone=False,
        ),
        SimpleNamespace(
            author=SimpleNamespace(id=12, name="stranger", bot=False, roles=[]),
            type=discord.MessageType.default,
            content="<@999999> Tin nhắn không có quyền",
            embeds=[],
            mention_everyone=False,
        ),
    ]

    class FakeChannel:
        async def history(self, limit: int = 100, oldest_first: bool = True):
            for m in messages:
                yield m

    bot.get_channel = lambda _cid: FakeChannel()  # type: ignore[method-assign]

    with patch.object(DiscordGeminiBot, "user", new_callable=PropertyMock, return_value=bot_user):
        restored = await bot._backfill_knowledge_channel()
        assert restored == 2
        entries = bot.knowledge_store.list_entries()
        assert [e.content for e in entries] == [
            "KPI mỗi ngày là 50 điểm.",
            "Thứ 7 có sự kiện lúc 20h.",
        ]

        # Should not duplicate or overwrite when store already has entries
        assert await bot._backfill_knowledge_channel() == 0

        # Live on_message in knowledge_channel_id: untagged message must NOT add knowledge
        untagged_msg = SimpleNamespace(
            author=SimpleNamespace(id=11, name="_ngkhoi.9999", bot=False, roles=[]),
            channel=SimpleNamespace(id=1572937441453539338),
            type=discord.MessageType.default,
            content="Chào mọi người ở kênh system ai",
            attachments=[],
            reference=None,
            mention_everyone=False,
            reply=AsyncMock(),
        )
        bot.process_commands = AsyncMock()  # type: ignore[method-assign]
        await bot.on_message(untagged_msg)  # type: ignore[arg-type]
        assert len(bot.knowledge_store.list_entries()) == 2
        assert untagged_msg.reply.await_count == 0

        # Live on_message in knowledge_channel_id: tagged message DOES update knowledge
        tagged_msg = SimpleNamespace(
            author=SimpleNamespace(id=11, name="_ngkhoi.9999", bot=False, roles=[]),
            channel=SimpleNamespace(id=1572937441453539338),
            type=discord.MessageType.default,
            content="<@999999> Quy định mới: họp staff tối Chủ Nhật.",
            attachments=[],
            reference=None,
            mention_everyone=False,
            reply=AsyncMock(),
        )
        await bot.on_message(tagged_msg)  # type: ignore[arg-type]
        assert len(bot.knowledge_store.list_entries()) == 3
        assert bot.knowledge_store.list_entries()[-1].content == "Quy định mới: họp staff tối Chủ Nhật."
        assert tagged_msg.reply.await_count == 1

        # Live on_message from STAFF BOT: untagged message must NOT add knowledge
        untagged_staff_bot = SimpleNamespace(
            author=SimpleNamespace(id=1572692030079893544, name="STAFF BOT", discriminator="3766", bot=True),
            channel=SimpleNamespace(id=1572937441453539338),
            type=discord.MessageType.default,
            content="Tin nhắn tự động không tag bot",
            embeds=[],
            mention_everyone=False,
            add_reaction=AsyncMock(),
        )
        await bot.on_message(untagged_staff_bot)  # type: ignore[arg-type]
        assert len(bot.knowledge_store.list_entries()) == 3
        assert untagged_staff_bot.add_reaction.await_count == 0

        # Live on_message from STAFF BOT: tagged message DOES update knowledge
        tagged_staff_bot = SimpleNamespace(
            author=SimpleNamespace(id=1572692030079893544, name="STAFF BOT", discriminator="3766", bot=True),
            channel=SimpleNamespace(id=1572937441453539338),
            type=discord.MessageType.default,
            content="<@999999> Thông báo mới từ STAFF BOT.",
            embeds=[],
            mention_everyone=False,
            add_reaction=AsyncMock(),
        )
        await bot.on_message(tagged_staff_bot)  # type: ignore[arg-type]
        assert len(bot.knowledge_store.list_entries()) == 4
        assert bot.knowledge_store.list_entries()[-1].content == "Thông báo mới từ STAFF BOT."
        assert tagged_staff_bot.add_reaction.await_count == 1


@pytest.mark.asyncio
async def test_staff_bot_nightly_help_reports_upsert_monthly_and_cumulative(tmp_path) -> None:
    config = BotConfig(
        discord_token="dummy",
        gemini_api_key=None,
        gemini_model="gemini-3.5-flash-lite",
        fallback_model="gemini-3.5-flash-lite",
        thinking_level="minimal",
        system_instruction="Be helpful.",
        guild_id=None,
        port=8080,
        knowledge_file=tmp_path / "staff_help.json",
    )
    bot = DiscordGeminiBot(config=config, ai_service=GeminiChatService(api_key=None))
    staff_bot_author = SimpleNamespace(
        id=1572692030079893544, name="STAFF BOT", discriminator="3766", bot=True
    )

    day1_monthly = SimpleNamespace(
        author=staff_bot_author,
        content="# TỔNG KẾT HỖ TRỢ #\n**< Helper >**\nVo Tien: 27\n**UPDATE HỖ TRỢ 14/12/2026**",
        embeds=[],
    )
    day2_monthly = SimpleNamespace(
        author=staff_bot_author,
        content="# TỔNG KẾT HỖ TRỢ #\n**< Helper >**\nVo Tien: 35\n**UPDATE HỖ TRỢ 15/12/2026**",
        embeds=[],
    )
    cumulative_report = SimpleNamespace(
        author=staff_bot_author,
        content="Bảng số liệu help tích lũy:\nVo Tien: 410\nLuon Dung: 950",
        embeds=[],
    )

    e1, u1 = await bot._ingest_trusted_bot_message(day1_monthly)
    e2, u2 = await bot._ingest_trusted_bot_message(day2_monthly)
    e3, u3 = await bot._ingest_trusted_bot_message(cumulative_report)

    assert u1 is False
    assert u2 is True
    assert e2.id == e1.id
    assert u3 is False

    entries = bot.knowledge_store.list_entries()
    assert len(entries) == 2
    prompt_section = bot.knowledge_store.build_prompt_section()
    assert "Vo Tien: 35" in prompt_section
    assert "Vo Tien: 27" not in prompt_section
    assert "Vo Tien: 410" in prompt_section

    key_m, _ = classify_staff_help_report(day2_monthly.content)
    key_c, _ = classify_staff_help_report(cumulative_report.content)
    assert key_m == "staff_help_monthly"
    assert key_c == "staff_help_cumulative"


@pytest.mark.asyncio
async def test_teach_url_summarizes_via_url_context_and_saves_knowledge(tmp_path) -> None:
    fake_client = FakeGenAIClient()
    config = BotConfig(
        discord_token="dummy",
        gemini_api_key=None,
        gemini_model="gemini-3.5-flash-lite",
        fallback_model="gemini-3.5-flash-lite",
        thinking_level="minimal",
        system_instruction="Be helpful.",
        guild_id=None,
        port=8080,
        knowledge_file=tmp_path / "url_teach.json",
    )
    service = GeminiChatService(
        api_key=None,
        model=config.gemini_model,
        thinking_level=config.thinking_level,
        client=fake_client,
    )
    bot = DiscordGeminiBot(config=config, ai_service=service)

    reply = await bot._execute_knowledge_command(
        "add",
        "https://example.com/luat-server",
        author="_ngkhoi.9999",
    )
    assert "Đã đọc link" in reply
    assert fake_client.aio.interactions.calls[0]["tools"] == [{"type": "url_context"}]
    assert fake_client.aio.interactions.calls[0]["store"] is False

    entries = bot.knowledge_store.list_entries()
    assert len(entries) == 1
    assert "[Kiến thức từ link: https://example.com/luat-server]" in entries[0].content
    assert "Reply #1:" in entries[0].content

    pdf_doc = DocumentInput.from_bytes(b"%PDF-1.4 sample", "application/pdf")
    pdf_reply = await bot._execute_knowledge_command(
        "add",
        "",
        author="_ngkhoi.9999",
        media=[pdf_doc],
        source_names=["so_tay_staff.pdf"],
    )
    assert "Đã đọc tài liệu" in pdf_reply
    assert len(bot.knowledge_store.list_entries()) == 2
    assert "[Kiến thức từ nguồn: so_tay_staff.pdf]" in bot.knowledge_store.list_entries()[1].content
    sent_pdf_input = fake_client.aio.interactions.calls[1]["input"]
    assert isinstance(sent_pdf_input, list)
    assert sent_pdf_input[1]["type"] == "document"


@pytest.mark.asyncio
async def test_event_store_full_lifecycle_points_cooldown_and_close(tmp_path) -> None:
    from src.events import (
        EventStore,
        VN_TZ,
        format_event_announcement,
        format_mission_card,
        format_public_result,
    )

    store = EventStore(file_path=tmp_path / "events.json")
    t_start = datetime(2026, 12, 20, 10, 0, tzinfo=VN_TZ)
    started, ends = await store.start_event(now=t_start)
    assert ends == datetime(2026, 12, 23, 0, 0, tzinfo=VN_TZ)
    assert store.is_event_open(now=t_start + timedelta(days=2)) is True
    assert store.is_event_open(now=ends) is False
    announcement_text = format_event_announcement(started, ends)
    assert "00H00 23/12/2026" in announcement_text
    assert "30–45 phút" in announcement_text
    assert "5 phút" in announcement_text
    assert "nhận ngay nhiệm vụ mới" in announcement_text

    # Easy (2 tasks, 0.5 pt), Hard (2 tasks, 2 pts), Super Hard (3 tasks, 6 pts)
    m_easy = await store.create_mission(
        user_id=101, discord_name="u1", character_name="Vo_Tien", tier="easy", now=t_start
    )
    assert len(m_easy.tasks) == 2
    assert m_easy.points == 0.5
    assert m_easy.reward == ""
    card_text = format_mission_card(m_easy, 0.0, confirmed=True)
    assert "/nopanh" in card_text
    assert "Quà mẫu" not in card_text
    assert "+0.5 điểm" in card_text

    # Cancel applies 5-minute cooldown (300s)
    await store.cancel_mission(101, now_ts=1000.0)
    assert store.get_active_mission(101) is None
    assert store.get_cooldown_remaining(101, now_ts=1150.0) == 150
    assert store.get_cooldown_remaining(101, now_ts=1301.0) == 0

    # Super hard (3 tasks, 6 pts) -> accept -> submit -> DONE -> reject -> supplement -> DONE -> approve
    m_super = await store.create_mission(
        user_id=202, discord_name="u2", character_name="Luon_Dung", tier="super_hard", now=t_start
    )
    assert len(m_super.tasks) == 3
    assert m_super.points == 6.0
    await store.accept_mission(m_super.mission_id, log_message_id=999, now=t_start)

    # Cannot mark DONE before uploading at least 1 proof image
    assert await store.mark_mission_done(m_super.mission_id, 202) is None

    submitted = await store.submit_proof(202, "https://cdn.example/proof1.png")
    assert submitted is not None and submitted.status == "accepted"

    # Still blocked from taking a 2nd mission BEFORE clicking DONE
    with pytest.raises(ValueError, match="active mission"):
        await store.create_mission(
            user_id=202, discord_name="u2", character_name="Luon_Dung", tier="easy", now=t_start
        )

    done_super = await store.mark_mission_done(m_super.mission_id, 202)
    assert done_super is not None and done_super.status == "pending_review"

    # Once DONE (pending_review), user 202 can IMMEDIATELY take unlimited new missions!
    m_second = await store.create_mission(
        user_id=202, discord_name="u2", character_name="Luon_Dung", tier="easy", now=t_start
    )
    assert m_second.mission_id != m_super.mission_id
    await store.accept_mission(m_second.mission_id, log_message_id=1000, now=t_start)
    await store.submit_proof(202, "https://cdn.example/second1.png")
    done_second = await store.mark_mission_done(m_second.mission_id, 202)
    assert done_second is not None and store.get_pending_review_count(202) == 2

    # Manager rejects m_super while m_second is also pending_review
    rejected = await store.reject_mission(m_super.mission_id, "Ảnh bị mờ")
    assert rejected is not None and rejected.status == "rejected"
    assert "Ảnh bị mờ" in format_public_result(
        rejected, status_label="Không duyệt", actor_name="_ngkhoi.9999", reason=rejected.reject_reason
    )

    supp = await store.submit_proofs(
        202,
        ["https://cdn.example/proof2.png", "https://cdn.example/proof3.png"],
        mission_id=m_super.mission_id,
    )
    assert supp is not None and len(supp.proof_urls) == 3 and supp.status == "rejected"

    # Submitting additional proofs repeatedly before DONE accumulates without limit
    more_batch = [f"https://cdn.example/proof{i}.png" for i in range(4, 15)]
    supp_more = await store.submit_proofs(202, more_batch, mission_id=m_super.mission_id)
    assert supp_more is not None and len(supp_more.proof_urls) == 14
    done_again = await store.mark_mission_done(m_super.mission_id, 202)
    assert done_again is not None and done_again.status == "pending_review"

    approved_res = await store.approve_mission(m_super.mission_id)
    assert approved_res is not None
    _, player = approved_res
    assert player.points == 6.0
    assert player.super_hard_count == 1
    assert player.rewards == []
    # Approving m_super must NOT disturb m_second which is still pending_review!
    assert store.find_mission_by_id(m_second.mission_id) is not None
    approved_second = await store.approve_mission(m_second.mission_id)
    assert approved_second is not None
    assert store.get_player_points("Luon_Dung") == 6.5
    assert store.get_active_mission(202) is None
    assert store.get_leaderboard()[0].name == "Luon_Dung"
    assert store.get_rewards_summary() == []

    # Close event preserves points!
    cleared = await store.close_event()
    assert cleared == 0
    assert store.is_event_open(now=t_start) is False
    assert store.get_player_points("Luon_Dung") == 6.5
    assert store.get_rewards_summary() == []


@pytest.mark.asyncio
async def test_event_views_single_dispatch_and_double_click_guards(tmp_path) -> None:
    import asyncio
    from unittest.mock import AsyncMock, MagicMock
    from discord.ui.view import ViewStore
    from src.event_views import (
        ConfirmCancelMissionView,
        MissionDecisionView,
        RejectedActionView,
        ReviewMissionView,
        _execute_cancel_mission,
        _handle_approve_mission,
        _handle_cancel_mission,
        _handle_confirm_mission,
        _handle_done_mission,
    )
    from src.events import EventStore, VN_TZ

    store = EventStore(file_path=tmp_path / "events.json")
    t_start = datetime(2026, 12, 20, 10, 0, tzinfo=VN_TZ)
    await store.start_event(now=t_start)

    # 1. Store-level single-mission & 10-min cooldown enforcement
    m1 = await store.create_mission(
        user_id=501, discord_name="u501", character_name="Test_One", tier="easy", now=t_start
    )
    with pytest.raises(ValueError, match="active mission"):
        await store.create_mission(
            user_id=501, discord_name="u501", character_name="Test_One", tier="hard", now=t_start
        )
    # Wrong mission_id cannot cancel active mission
    assert await store.cancel_mission(501, now_ts=1000.0, mission_id="deadbeef00") is None
    assert store.get_active_mission(501) is not None
    # Approve refuses non-pending_review mission
    assert await store.approve_mission(m1.mission_id) is None

    # 2. All event views must be fully dynamic (ZERO duplicate entries in ViewStore._views)
    fake_bot = MagicMock()
    fake_bot.event_store = store
    fake_bot._event_processing_missions = set()
    fake_bot._event_rolling_users = set()
    fake_bot._event_supplement_targets = {}
    fake_bot.is_event_manager = MagicMock(return_value=True)
    fake_bot.config = MagicMock(
        event_log_channel_id=111, event_channel_id=222, event_result_channel_id=333
    )

    vs = ViewStore(MagicMock())
    review_view = ReviewMissionView(fake_bot, m1.mission_id)
    review_labels = [child.item.label for child in review_view.children]
    assert review_labels == ["DUYỆT", "KHÔNG DUYỆT / BỔ SUNG", "HỦY NHIỆM VỤ"]

    confirmed_view = MissionDecisionView(fake_bot, m1.mission_id, confirmed=True)
    assert [child.item.label for child in confirmed_view.children] == ["XÁC NHẬN DONE", "HỦY NHIỆM VỤ"]
    nopanh_view = MissionDecisionView(fake_bot, m1.mission_id, confirmed=True, allow_cancel=False)
    assert [child.item.label for child in nopanh_view.children] == ["XÁC NHẬN DONE"]

    confirm_cancel_view = ConfirmCancelMissionView(fake_bot, m1.mission_id)
    assert [child.item.label for child in confirm_cancel_view.children] == ["XÁC NHẬN", "HỦY"]

    for view_obj in (
        MissionDecisionView(fake_bot, m1.mission_id, confirmed=False),
        confirmed_view,
        confirm_cancel_view,
        review_view,
        RejectedActionView(fake_bot, m1.mission_id),
    ):
        vs.add_view(view_obj, message_id=123456)
    assert vs._views == {}
    assert len(vs._dynamic_items) == 1

    # 3. Concurrent double-click on XÁC NHẬN must only post ONE log message
    log_channel = MagicMock()
    sent_msg = MagicMock(id=77777)

    async def slow_send(*args, **kwargs):
        await asyncio.sleep(0.05)
        return sent_msg

    log_channel.send = AsyncMock(side_effect=slow_send)
    log_msg_obj = MagicMock()
    log_msg_obj.edit = AsyncMock()
    log_channel.fetch_message = AsyncMock(return_value=log_msg_obj)

    event_channel = MagicMock()
    event_channel.send = AsyncMock()
    result_channel = MagicMock()
    result_channel.send = AsyncMock()
    fake_bot.get_channel = MagicMock(
        side_effect=lambda cid: {111: log_channel, 222: event_channel, 333: result_channel}.get(cid)
    )

    def make_interaction(uid: int):
        inter = MagicMock()
        inter.user = MagicMock(id=uid)
        inter.user.__str__ = lambda _s: f"user_{uid}"
        inter.response = MagicMock()
        inter.response.defer = AsyncMock()
        inter.response.send_message = AsyncMock()
        inter.edit_original_response = AsyncMock()
        inter.followup = MagicMock()
        inter.followup.send = AsyncMock()
        return inter

    inter1 = make_interaction(501)
    inter2 = make_interaction(501)
    await asyncio.gather(
        _handle_confirm_mission(fake_bot, m1.mission_id, inter1),
        _handle_confirm_mission(fake_bot, m1.mission_id, inter2),
    )
    assert log_channel.send.await_count == 1
    assert inter2.response.send_message.await_count == 1
    assert store.get_active_mission(501).status == "accepted"

    # 4. Submit proofs -> click XÁC NHẬN DONE -> unlocks user immediately -> manager approves cleanly
    await store.submit_proofs(501, ["https://cdn.example/a.png", "https://cdn.example/b.png"])
    done_inter = make_interaction(501)
    await _handle_done_mission(fake_bot, m1.mission_id, done_inter)
    assert done_inter.response.defer.await_count == 1
    assert store.find_mission_by_id(m1.mission_id).status == "pending_review"
    assert store.get_working_mission(501) is None

    # Stale cancel button must NEVER cancel a mission that is already DONE (pending_review)!
    assert await store.cancel_mission(501, mission_id=m1.mission_id) is None
    assert store.find_mission_by_id(m1.mission_id) is not None
    assert store.get_cooldown_remaining(501) == 0

    mgr_inter = make_interaction(999)
    await _handle_approve_mission(fake_bot, m1.mission_id, mgr_inter)
    assert mgr_inter.response.defer.await_count == 1
    assert store.find_mission_by_id(m1.mission_id) is None
    assert store.get_player_points("Test_One") == 0.5
    assert log_msg_obj.edit.await_count >= 2
    assert result_channel.send.await_count == 1
    assert event_channel.send.await_count == 0

    # User can immediately roll a new mission after approval, and canceling enforces 5-min cooldown
    m2 = await store.create_mission(
        user_id=501, discord_name="u501", character_name="Test_One", tier="easy", now=t_start
    )
    # Clicking HỦY NHIỆM VỤ first opens confirmation (does NOT cancel yet), then XÁC NHẬN cancels it
    cancel_prompt_inter = make_interaction(501)
    await _handle_cancel_mission(fake_bot, m2.mission_id, cancel_prompt_inter)
    assert store.find_mission_by_id(m2.mission_id) is not None
    assert cancel_prompt_inter.response.send_message.await_count == 1
    assert "5 phút" in cancel_prompt_inter.response.send_message.call_args.args[0]

    cancel_ok_inter = make_interaction(501)
    await _execute_cancel_mission(fake_bot, m2.mission_id, cancel_ok_inter)
    assert store.find_mission_by_id(m2.mission_id) is None

    # Test cooldown timing deterministically via store.cancel_mission
    m2_cd = await store.create_mission(
        user_id=502, discord_name="u502", character_name="Test_CD", tier="easy", now=t_start
    )
    await store.cancel_mission(502, now_ts=5000.0, mission_id=m2_cd.mission_id)
    with pytest.raises(ValueError, match="cooldown"):
        await store.create_mission(
            user_id=502,
            discord_name="u502",
            character_name="Test_CD",
            tier="easy",
            now=t_start,
            now_ts=5150.0,
        )

    # Manager cancel on pending_review mission removes mission with reason & NO 10-min cooldown
    from src.events import format_log_card

    m3 = await store.create_mission(
        user_id=601, discord_name="u601", character_name="Test_Two", tier="hard", now=t_start
    )
    await store.accept_mission(m3.mission_id, log_message_id=888, now=t_start)
    await store.submit_proofs(601, ["https://cdn.example/c.png"])
    await store.mark_mission_done(m3.mission_id, 601)
    cancelled_by_mgr = await store.manager_cancel_mission(
        m3.mission_id, "Ảnh chụp không hợp lệ"
    )
    assert cancelled_by_mgr is not None
    assert cancelled_by_mgr.reject_reason == "Ảnh chụp không hợp lệ"
    assert store.get_active_mission(601) is None
    assert store.get_cooldown_remaining(601) == 0
    # Player 601 can immediately create a new mission without waiting 10 minutes
    m3_next = await store.create_mission(
        user_id=601, discord_name="u601", character_name="Test_Two", tier="easy", now=t_start
    )
    assert m3_next.mission_id != m3.mission_id
    log_text = format_log_card(cancelled_by_mgr, 0.0, "Hủy nhiệm vụ")
    assert "**Lý do hủy:** Ảnh chụp không hợp lệ" in log_text

    # Point adjustment (/setdiem cong / tru): add creates missing player, deduct clamps at 0.0
    assert await store.adjust_player_points("Khong_Ton_Tai", -1.0, create_if_missing=False) is None
    added = await store.adjust_player_points("New_Member", 2.5, create_if_missing=True)
    assert added is not None and added[1] == 0.0 and added[2] == 2.5
    deducted = await store.adjust_player_points("Test_One", -0.5, create_if_missing=False)
    assert deducted is not None
    p_after, old_p, new_p = deducted
    assert old_p == 0.5 and new_p == 0.0 and p_after.points == 0.0
    deducted_clamp = await store.adjust_player_points("test_one", -10.0, create_if_missing=False)
    assert deducted_clamp is not None and deducted_clamp[2] == 0.0

    # Reset leaderboard wipes players, missions, cooldowns, and daily /nhiemvu
    wiped_count = await store.reset_leaderboard()
    assert wiped_count == 2
    assert store.get_leaderboard() == []
    assert store.active_missions == {}
    assert store.cooldowns == {}


@pytest.mark.asyncio
async def test_dynamic_mission_generator_variety_and_daily_nhiemvu_cap(tmp_path) -> None:
    import random
    from src.events import EventStore, VN_TZ
    from src.mission_generator import generate_mission_tasks

    rng = random.Random(42)

    # 1. Verify task counts and phrasing variety across all 3 tiers
    easy_seen: set[str] = set()
    hard_seen: set[str] = set()
    super_seen: set[str] = set()
    for _ in range(60):
        t_e, q_e = generate_mission_tasks("easy", remaining_nhiemvu=10, rng=rng)
        assert len(t_e) == 2 and q_e <= 1
        easy_seen.update(t_e)

        t_h, q_h = generate_mission_tasks("hard", remaining_nhiemvu=10, rng=rng)
        assert len(t_h) == 2 and q_h <= 6
        assert all("Job Pizza" not in t and "Job Grab" not in t for t in t_h)
        hard_seen.update(t_h)

        t_s, q_s = generate_mission_tasks("super_hard", remaining_nhiemvu=10, rng=rng)
        assert len(t_s) == 3 and q_s <= 8
        assert all("Job Pizza" not in t and "Job Grab" not in t for t in t_s)
        super_seen.update(t_s)

    assert len(easy_seen) >= 12
    assert len(hard_seen) >= 20
    assert len(super_seen) >= 25

    # 2. When remaining_nhiemvu == 0, /nhiemvu must NEVER be rolled in any tier
    for tier in ("easy", "hard", "super_hard"):
        for _ in range(50):
            tasks, quota = generate_mission_tasks(tier, remaining_nhiemvu=0, rng=rng)
            assert quota == 0
            assert all("/nhiemvu" not in t for t in tasks)

    # 3. When remaining_nhiemvu == 3, quota never exceeds 3 and super_hard skips /nhiemvu
    for _ in range(50):
        _, q_h = generate_mission_tasks("hard", remaining_nhiemvu=3, rng=rng)
        assert q_h <= 3
        _, q_s = generate_mission_tasks("super_hard", remaining_nhiemvu=3, rng=rng)
        assert q_s == 0

    # 4. Persistence & next-day UTC+7 reset in EventStore
    day1 = datetime(2026, 12, 27, 14, 0, tzinfo=VN_TZ)
    day2 = datetime(2026, 12, 28, 0, 5, tzinfo=VN_TZ)
    store = EventStore(file_path=tmp_path / "events_nv.json")
    await store.start_event(now=day1)

    m = await store.create_mission(
        user_id=777, discord_name="u777", character_name="Test_NV", tier="hard", now=day1
    )
    m.nhiemvu_quota = 6
    await store.accept_mission(m.mission_id, now=day1)
    await store.submit_proof(777, "https://cdn.example/nv.png")
    await store.mark_mission_done(m.mission_id, 777)
    # In-flight pending_review mission reserves its /nhiemvu quota immediately
    assert store.get_daily_nhiemvu_remaining(777, now=day1) == 4
    await store.approve_mission(m.mission_id, now=day1)

    assert store.get_daily_nhiemvu_used(777, now=day1) == 6
    assert store.get_daily_nhiemvu_remaining(777, now=day1) == 4
    reloaded = EventStore(file_path=tmp_path / "events_nv.json")
    assert reloaded.get_daily_nhiemvu_used(777, now=day1) == 6
    assert reloaded.get_daily_nhiemvu_remaining(777, now=day1) == 4
    assert reloaded.get_daily_nhiemvu_used(777, now=day2) == 0
    assert reloaded.get_daily_nhiemvu_remaining(777, now=day2) == 10

    # 5. Stress test: 25 consecutive stacked missions in 1 day must NEVER exceed 10 /nhiemvu total
    stress_store = EventStore(file_path=tmp_path / "events_stress.json")
    await stress_store.start_event(now=day1)
    total_nv_assigned = 0
    for idx in range(25):
        tier = ("easy", "hard", "super_hard")[idx % 3]
        mission = await stress_store.create_mission(
            user_id=888,
            discord_name="u888",
            character_name="Stress_User",
            tier=tier,
            now=day1,
        )
        total_nv_assigned += mission.nhiemvu_quota
        assert total_nv_assigned <= 10
        await stress_store.accept_mission(mission.mission_id, now=day1)
        await stress_store.submit_proof(888, f"https://cdn.example/s{idx}.png")
        await stress_store.mark_mission_done(mission.mission_id, 888)
        # Approve half immediately and leave half stacked in pending_review
        if idx % 2 == 0:
            await stress_store.approve_mission(mission.mission_id, now=day1)
    assert total_nv_assigned <= 10
    assert stress_store.get_daily_nhiemvu_remaining(888, now=day1) == 10 - total_nv_assigned


@pytest.mark.asyncio
async def test_staff_roster_and_rename_auto_binding_and_one_click_roll(tmp_path) -> None:
    from unittest.mock import AsyncMock, MagicMock, patch
    from src.event_views import EventPanelView
    from src.events import (
        EventStore,
        VN_TZ,
        is_rename_approval,
        parse_rename_application,
        parse_staff_roster_names,
    )

    roster_sample = """@everyone
========= Danh Sách =========
< Cộng Tác Viên >
CTV HaTheDu
None
< Advisors STAFF >
Senior Hatsune Miku
Community Advisor Luon Dung
< Support STAFF >
Support Kiser Maxter
Support Erliing Haaland
Support Patrick Jane
Support Vo Quang Tien
< Helper STAFF >
Helper Wiliam Tuong
Helper Nguyen Akasi
Helper Hien Phuong
"""
    parsed_roster = parse_staff_roster_names(roster_sample)
    assert parsed_roster == [
        "HaTheDu",
        "Hatsune_Miku",
        "Luon_Dung",
        "Kiser_Maxter",
        "Erliing_Haaland",
        "Patrick_Jane",
        "Vo_Quang_Tien",
        "Wiliam_Tuong",
        "Nguyen_Akasi",
        "Hien_Phuong",
    ]

    assert parse_rename_application(
        "***Đơn Xin Đổi Tên***\n- Tên Cũ : Vo Tien\n- Tên Muốn Đổi : Vo Quang Tien\n- Lý Do : sở thích"
    ) == ("Vo_Tien", "Vo_Quang_Tien")
    assert is_rename_approval("Duyệt !") is True
    assert is_rename_approval("# Duyệt!!!") is True
    assert is_rename_approval("duyệt") is True
    assert is_rename_approval("# Không Duyệt!!! Name Non-Rp") is False

    store = EventStore(file_path=tmp_path / "events_staff.json")
    t_start = datetime(2026, 12, 27, 10, 0, tzinfo=VN_TZ)
    await store.start_event(now=t_start)
    await store.update_staff_roster(parsed_roster)

    # Nickname auto-matching against #danh-sach-doi-ngu
    assert store.match_roster_name("⑫ Community Advisor▮Luon Dung [Mixi]") == "Luon_Dung"
    assert store.match_roster_name("Senior▮Hatsune Miku [G-AE]") == "Hatsune_Miku"
    assert store.match_roster_name("Random Newbie") is None

    # Leaderboard point migration when a rename is approved in #rename
    m_old = await store.create_mission(
        user_id=111, discord_name="tien", character_name="Vo_Tien", tier="hard", now=t_start
    )
    await store.accept_mission(m_old.mission_id, now=t_start)
    await store.submit_proof(111, "https://cdn.example/old.png")
    await store.mark_mission_done(m_old.mission_id, 111)
    await store.approve_mission(m_old.mission_id, now=t_start)
    assert store.get_player_points("Vo_Tien") == 2.0

    canonical = await store.apply_character_rename(111, "Vo Tien", "Vo Quang Tien")
    assert canonical == "Vo_Quang_Tien"
    assert store.get_user_character_name(111) == "Vo_Quang_Tien"
    assert store.get_player_points("Vo_Tien") == 0.0
    assert store.get_player_points("Vo_Quang_Tien") == 2.0

    # 1-click roll skips CharacterNameModal for matched roster member!
    fake_bot = MagicMock()
    fake_bot.event_store = store
    fake_bot._event_rolling_users = set()
    panel = EventPanelView(fake_bot)

    inter = MagicMock()
    inter.user = MagicMock(id=222, display_name="⑫ Community Advisor▮Luon Dung [Mixi]")
    inter.user.name = "luon_dung"
    inter.user.__str__ = lambda _s: "luon_dung"
    inter.response = MagicMock()
    inter.response.send_message = AsyncMock()
    inter.response.send_modal = AsyncMock()
    inter.edit_original_response = AsyncMock()

    with patch("src.event_views.asyncio.sleep", new=AsyncMock()):
        await panel._open_modal(inter, "easy")

    assert inter.response.send_modal.await_count == 0
    assert inter.response.send_message.await_count == 1
    assert store.get_user_character_name(222) == "Luon_Dung"
    assert store.get_working_mission(222).character_name == "Luon_Dung"

    # Truly unknown user still gets the 1-time CharacterNameModal
    unknown_inter = MagicMock()
    unknown_inter.user = MagicMock(id=333, display_name="Guest_New")
    unknown_inter.user.name = "guest_new"
    unknown_inter.response = MagicMock()
    unknown_inter.response.send_modal = AsyncMock()
    await panel._open_modal(unknown_inter, "easy")
    assert unknown_inter.response.send_modal.await_count == 1


@pytest.mark.asyncio
async def test_xemnhiemvu_daily_list_inspect_and_next_day_auto_clear(tmp_path) -> None:
    from unittest.mock import AsyncMock, MagicMock
    from discord.ui.view import ViewStore
    from src.event_views import MissionInspectView, _handle_inspect_mission
    from src.events import EventStore, VN_TZ

    day1 = datetime(2026, 12, 27, 15, 0, tzinfo=VN_TZ)
    day2 = datetime(2026, 12, 28, 0, 1, tzinfo=VN_TZ)
    store = EventStore(file_path=tmp_path / "events_daily_view.json")
    await store.start_event(now=day1)

    # Mission 1: accepted -> uploaded 2 proofs -> DONE -> approved (goes to daily_history)
    m1 = await store.create_mission(
        user_id=404, discord_name="u404", character_name="Hatsune_Miku", tier="hard", now=day1
    )
    await store.accept_mission(m1.mission_id, now=day1)
    await store.submit_proofs(404, ["https://cdn.example/1.png", "https://cdn.example/2.png"])
    await store.mark_mission_done(m1.mission_id, 404)
    await store.approve_mission(m1.mission_id, now=day1)

    # Mission 2: accepted -> uploaded 1 proof -> still in-flight (not DONE yet), later time
    m2 = await store.create_mission(
        user_id=404,
        discord_name="u404",
        character_name="Hatsune_Miku",
        tier="easy",
        now=day1 + timedelta(minutes=30),
    )
    await store.accept_mission(m2.mission_id, now=day1 + timedelta(minutes=30))
    await store.submit_proofs(404, ["https://cdn.example/3.png"])

    today_list = store.get_today_user_missions(404, now=day1)
    assert len(today_list) == 2
    # Ordered chronologically #1 (m1 at 15:00), #2 (m2 at 15:30)
    assert [item["mission_id"] for item in today_list] == [m1.mission_id, m2.mission_id]
    by_id = {item["mission_id"]: item for item in today_list}
    assert by_id[m1.mission_id]["status"] == "approved"
    assert len(by_id[m1.mission_id]["proof_urls"]) == 2
    assert by_id[m2.mission_id]["status"] == "accepted"
    assert len(by_id[m2.mission_id]["proof_urls"]) == 1

    # MissionInspectView for <=5 missions uses dynamic inspect buttons (no duplicate ViewStore entries)
    fake_bot = MagicMock()
    fake_bot.event_store = store
    view = MissionInspectView(fake_bot, today_list)
    vs = ViewStore(MagicMock())
    vs.add_view(view, message_id=99999)
    assert vs._views == {}
    assert len(view.children) == 2

    # Inspecting m1 shows full tasks + 2 proof image embeds
    inter = MagicMock()
    inter.user = MagicMock(id=404)
    inter.response = MagicMock()
    inter.response.send_message = AsyncMock()
    inter.followup = MagicMock()
    inter.followup.send = AsyncMock()
    # Patch VN_TZ today check to day1 via find_today_mission_for_view
    store.find_today_mission_for_view = lambda uid, mid: EventStore.find_today_mission_for_view(
        store, uid, mid, now=day1
    )
    await _handle_inspect_mission(fake_bot, m1.mission_id, inter)
    assert inter.response.send_message.await_count == 1
    sent_kwargs = inter.response.send_message.call_args.kwargs
    assert m1.mission_id in sent_kwargs["content"]
    assert len(sent_kwargs["embeds"]) == 2

    # Next day (00:01 UTC+7): /xemnhiemvu list automatically clears to empty!
    assert store.get_today_user_missions(404, now=day2) == []
    assert store.daily_history == []

    # /trogiupsukien hides manager commands from regular members, shows them to managers
    cfg = BotConfig(
        discord_token="dummy",
        gemini_api_key=None,
        gemini_model="gemini-3.5-flash-lite",
        fallback_model="gemini-3.5-flash-lite",
        thinking_level="minimal",
        system_instruction="Be helpful.",
        guild_id=None,
        port=8080,
        knowledge_file=tmp_path / "k_help.json",
        event_file=tmp_path / "e_help.json",
    )
    bot = DiscordGeminiBot(config=cfg, ai_service=GeminiChatService(api_key=None))
    bot._register_commands()
    cmd = bot.tree.get_command("trogiupsukien")
    assert cmd is not None

    member_inter = MagicMock()
    member_inter.user = SimpleNamespace(id=5001, name="normal_staff", roles=[])
    member_inter.response = MagicMock()
    member_inter.response.send_message = AsyncMock()
    await cmd.callback(member_inter)
    member_embed = member_inter.response.send_message.call_args.kwargs["embed"]
    member_text = " ".join(f.name + " " + f.value for f in member_embed.fields)
    assert "/nopanh" in member_text and "/xemnhiemvu" in member_text
    assert "/sukien" not in member_text and "/setdiem" not in member_text and "10/ngày" not in member_text

    mgr_inter = MagicMock()
    mgr_inter.user = SimpleNamespace(
        id=5002, name="mgr_user", roles=[SimpleNamespace(name="Manager Department")]
    )
    mgr_inter.response = MagicMock()
    mgr_inter.response.send_message = AsyncMock()
    await cmd.callback(mgr_inter)
    mgr_embed = mgr_inter.response.send_message.call_args.kwargs["embed"]
    mgr_text = " ".join(f.name + " " + f.value for f in mgr_embed.fields)
    assert "/sukien bat" in mgr_text and "/setdiem" in mgr_text
    assert bot.tree.get_command("trudiem") is None


@pytest.mark.asyncio
async def test_health_endpoints_return_ok() -> None:
    app = create_health_app(lambda: {"status": "ok", "bot_ready": True, "guild_count": 2})
    async with TestClient(TestServer(app)) as client:
        for path in ("/", "/health"):
            resp = await client.get(path)
            assert resp.status == 200
            data = await resp.json()
            assert data == {"status": "ok", "bot_ready": True, "guild_count": 2}
