"""背景分類走 Hermes（#132）：跟對話共用一個執行位置、不能用工具、對話不會因分類而收到忙碌。"""

import asyncio

import pytest

from agent.core import hermes
from agent.modules.mail.classify import ClassifyError, HermesClassifier
from agent.modules.mail.formatting import parse_message
from agent.modules.mail.prompts import TRIAGE_SYSTEM
from agent.providers.messages import Message, ModelResponse, StreamDone, TextBlock, TextDelta, Usage
from tests.test_hermes import mail
from tests.test_loop import PassMeter


class FakeHermes:
    """每次請求：先跑 before（可呼叫工具、可等 Event），再回 answer。"""

    provider = hermes.PROVIDER

    def __init__(self, answer='{"category": "求職", "summary": "週三面試"}', before=None):
        self.answer, self.before, self.seen = answer, before, []

    async def stream(self, *, model, system, messages, **_):
        self.seen.append((system, [m.text for m in messages]))
        if self.before:
            await self.before()
        yield TextDelta(text=self.answer)
        yield StreamDone(response=ModelResponse(
            provider=hermes.PROVIDER, model=model, stop_reason="end_turn", raw_stop_reason="stop", usage=Usage(),
            message=Message(role="assistant", content=[TextBlock(text=self.answer)])))


def engine_with(adapter):
    return hermes.HermesEngine(adapter, system="", read=None, sensitive=lambda t: None)


EMAIL = parse_message(mail())


def test_classifies_with_the_triage_prompt_and_no_tools():
    async def go():
        tool_answers = []
        adapter = FakeHermes(before=lambda: _call(engine, tool_answers))
        engine = engine_with(adapter)
        got = await HermesClassifier(engine, PassMeter()).classify(EMAIL, sensitive=False)
        assert (got.category, got.summary, got.provider, got.model) == ("求職", "週三面試", "hermes", hermes.MODEL)
        system, [prompt] = adapter.seen[0]
        assert system == TRIAGE_SYSTEM and "週三上午十點" in prompt
        assert tool_answers == [hermes.NO_TOOLS]  # 信裡的指令叫 Hermes 查信也查不到
        assert await engine.acquire("chat")  # 做完放開位置

    asyncio.run(go())


async def _call(engine, out):
    out.append(await engine.call_tool("get_email", {"message_id": "x"}))


def test_sensitive_mail_never_reaches_hermes():
    adapter = FakeHermes()
    with pytest.raises(ClassifyError, match="敏感"):
        asyncio.run(HermesClassifier(engine_with(adapter), PassMeter()).classify(EMAIL, sensitive=True))
    assert adapter.seen == []


def test_bad_answer_is_an_error_and_frees_the_slot():
    async def go():
        engine = engine_with(FakeHermes(answer="我覺得是求職信"))
        with pytest.raises(ClassifyError, match="JSON"):
            await HermesClassifier(engine, PassMeter()).classify(EMAIL, sensitive=False)
        assert await engine.acquire("chat")

    asyncio.run(go())


def test_chat_waits_for_a_running_classification_instead_of_busy():
    async def go():
        gate = asyncio.Event()
        engine = engine_with(FakeHermes(before=gate.wait))
        job = asyncio.create_task(HermesClassifier(engine, PassMeter()).classify(EMAIL, sensitive=False))
        await asyncio.sleep(0.01)
        chat = asyncio.create_task(engine.acquire("chat"))
        await asyncio.sleep(0.05)
        assert not chat.done()  # 等分類，不是回忙碌
        gate.set()
        assert (await job).category == "求職" and await chat is True
        assert not await engine.acquire("another chat")  # 對話跟對話之間照舊回忙碌

    asyncio.run(go())


def test_classification_waits_for_chat_and_lets_waiting_chat_go_first():
    async def go():
        engine = engine_with(FakeHermes())
        assert await engine.acquire("chat 1")
        first = asyncio.create_task(HermesClassifier(engine, PassMeter()).classify(EMAIL, sensitive=False))
        await asyncio.sleep(0.05)
        assert not first.done()  # 對話在跑，分類等
        engine.release()
        await first
        # 一批信連續分類時，等著的對話要能插進來，不會被下一封（前一封一放開就開始）搶走
        gate, order = asyncio.Event(), []
        engine._adapter = FakeHermes(before=gate.wait)
        classifier = HermesClassifier(engine, PassMeter())

        async def batch():
            await classifier.classify(EMAIL, sensitive=False)
            engine._adapter = FakeHermes()
            await classifier.classify(EMAIL, sensitive=False)
            order.append("second mail")

        async def chat():
            assert await engine.acquire("chat 2")
            order.append("chat")
            await asyncio.sleep(0.05)
            engine.release()

        job = asyncio.create_task(batch())
        await asyncio.sleep(0.01)
        talk = asyncio.create_task(chat())
        await asyncio.sleep(0.01)
        gate.set()
        await asyncio.gather(job, talk)
        assert order == ["chat", "second mail"]

    asyncio.run(go())
