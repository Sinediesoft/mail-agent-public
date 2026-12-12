"""LINE 對話：分段、reply 與 push、只走 Hermes、跟網頁共用對話（決策 #127–#131）。

用 test_hermes 的假 Hermes（真的 HTTP 與 MCP）；LINE 的回覆與推播換成記錄下來。
"""

import asyncio
import itertools
from datetime import timedelta

from agent.approvals.flex import approval_card, parse_postback
from agent.core import hermes, line
from agent.core.approvals import ApprovalStore
from agent.core.line import LineChat, messages, plain
from agent.db.tables import Approval
from tests.test_chat import NOW, wait_done, with_db
from tests.test_hermes import world
from tests.test_triage import needs_db


class Clock:
    """往後一微秒一跳（執行要有先後），也能整段往後撥。"""

    def __init__(self):
        self.base, self._n = NOW, itertools.count()

    def __call__(self):
        return self.base + timedelta(microseconds=next(self._n))

    def skip(self, minutes):
        self.base += timedelta(minutes=minutes)


def shown(m):
    """文字訊息記內文；送審卡片記成「卡片 #id」，按鈕的 postback 另外留著讓測試按。"""
    if m["type"] == "text":
        return m["text"]
    title = m["contents"]["header"]["contents"][0]["text"]
    return "卡片 " + title.rsplit(" ", 1)[1]


def buttons(m):
    footer = m["contents"]["footer"]["contents"]
    return {b["action"]["data"].split("&")[0].removeprefix("act="): b["action"]["data"] for b in footer}


class Phone:
    def __init__(self, fail_reply=False):
        self.replies, self.pushes, self.fail_reply = [], [], fail_reply
        self.got = asyncio.Event()

    async def reply(self, token, msgs):
        if self.fail_reply:
            raise RuntimeError("Invalid reply token")
        self.replies.append((token, [shown(m) for m in msgs]))
        self.got.set()

    async def push(self, msgs):
        self.pushes.append([shown(m) for m in msgs])
        self.got.set()


def setup(chat, phone=None, **kw):
    chat.deps.now = clock = Clock()
    phone = phone or Phone()
    return LineChat(chat, reply=phone.reply, push=phone.push, **kw), phone, clock


_ids = itertools.count()


def msg(text):
    i = next(_ids)
    return {"type": "message", "text": text, "reply_token": f"tok{i}", "event_id": f"ev{i}"}


async def line_conversations(chat):
    return [c for c in await chat.list() if c["channel"] == "line"]


# ---- 純文字與切訊息 ----

def test_markdown_becomes_plain_text():
    assert plain("## 標題\n\n1. **面試邀請**\n   2026-12-10・`週三`\n看 [範例求職平台](https://www.jobs.example.com/x)\n\n\n\n```\n程式\n```") == (
        "標題\n\n1. 面試邀請\n   2026-12-10・週三\n看 範例求職平台（https://www.jobs.example.com/x）\n\n程式")


def test_long_answers_split_between_paragraphs_and_stop_at_five():
    para = "字" * 3000
    out = messages("\n\n".join([para] * 3))
    assert [len(m["text"]) for m in out] == [3000, 3000, 3000] and out[0]["type"] == "text"
    huge = messages("x" * (line.TEXT_LIMIT * 7))
    assert len(huge) == line.MAX_MESSAGES and all(len(m["text"]) <= line.TEXT_LIMIT for m in huge)
    assert huge[-1]["text"].endswith(line.TOO_LONG)
    assert messages("  ") == [{"type": "text", "text": line.NO_REPLY}]


# ---- 端到端 ----

@needs_db
def test_message_goes_to_hermes_and_the_answer_is_replied_for_free():
    async def test(maker):
        async with world(maker) as (chat, fake, _):
            bot, phone, _ = setup(chat)
            fake.scripts = [["我查一下。", ("search_emails", {"query": "面試"}), "**面試邀請**\n週三上午十點"]]
            await bot.on_event(msg("最近有面試嗎"))
            assert [texts for _, texts in phone.replies] == [["我查一下。\n\n面試邀請\n週三上午十點"]] and phone.pushes == []
            [c] = await line_conversations(chat)
            assert c["model"] == hermes.SELECTION and c["title"] == "最近有面試嗎"
            got = await chat.get(c["id"])  # 網頁看得到同一段，工具卡片也在
            assert [m["role"] for m in got["messages"]] == ["user", "assistant", "user", "assistant"]
            assert "週三上午十點" in fake.tool_results[0]

    with_db(test)


@needs_db
def test_conversation_continues_for_30_minutes_including_web_turns():
    async def test(maker):
        async with world(maker) as (chat, fake, _):
            bot, phone, clock = setup(chat)
            fake.scripts = [["一"], ["二"], ["三"], ["四"], ["五"]]
            await bot.on_event(msg("早安"))
            [c] = await line_conversations(chat)
            clock.skip(10)
            run = await chat.send(c["id"], "網頁上接著問")  # 網頁接著聊同一段
            await wait_done(chat, run["run_id"])
            clock.skip(25)  # 離上一次動靜 25 分鐘
            await bot.on_event(msg("剛剛網頁問了什麼"))
            assert [m["content"] for m in fake.seen[2][1:]] == [
                "[時間]早安", "一", "[時間]網頁上接著問", "二", "[時間]剛剛網頁問了什麼"]
            assert len(await line_conversations(chat)) == 1

            clock.skip(31)
            await bot.on_event(msg("下午好"))
            assert len(await line_conversations(chat)) == 2 and len(fake.seen[3]) == 2  # 系統提示＋這句

            await bot.on_event(msg("/新對話"))
            await bot.on_event(msg("重新開始"))
            assert phone.replies[-2][1] == [line.STARTED] and len(await line_conversations(chat)) == 3
            assert len(fake.seen[4]) == 2

    with_db(test)


@needs_db
def test_switching_the_conversation_to_python_on_the_web_starts_a_new_line_one():
    async def test(maker):
        async with world(maker) as (chat, fake, _):
            bot, phone, _ = setup(chat)
            fake.scripts = [["好"], ["新的"]]
            await bot.on_event(msg("嗨"))
            [c] = await line_conversations(chat)
            await chat.update(c["id"], mode="fast")  # 網頁改用 Python 引擎
            await bot.on_event(msg("再來"))
            assert phone.replies[-1][1] == ["新的"] and len(await line_conversations(chat)) == 2

    with_db(test)


@needs_db
def test_slow_work_says_so_then_pushes_the_answer():
    async def test(maker):
        async with world(maker) as (chat, fake, _):
            bot, phone, _ = setup(chat, patience=0.2)
            gate = asyncio.Event()
            fake.scripts = [["開始比較，", gate, "第一名是 A。"]]
            task = asyncio.create_task(bot.on_event(msg("比較這週的職缺")))
            await phone.got.wait()
            assert [texts for _, texts in phone.replies] == [[line.WORKING]] and phone.pushes == []
            gate.set()
            await task
            assert phone.pushes == [["開始比較，第一名是 A。"]]

    with_db(test)


@needs_db
def test_busy_sensitive_and_non_text_messages_get_an_explanation():
    async def test(maker):
        async with world(maker) as (chat, fake, _):
            bot, phone, _ = setup(chat)
            gate = asyncio.Event()
            fake.scripts = [["網頁上的", gate, "好了"]]
            web = await chat.create()
            run = await chat.send(web["id"], "網頁先問")  # Hermes 同時只跑一個
            while not fake.seen:
                await asyncio.sleep(0.01)
            await bot.on_event(msg("LINE 也問"))
            assert phone.replies[-1][1] == [line.BUSY]
            gate.set()
            await wait_done(chat, run["run_id"])

            await bot.on_event(msg("我的薪資單在哪"))  # 送出前就暫停，Hermes 收不到
            assert phone.replies[-1][1] == [hermes.SENSITIVE] and len(fake.seen) == 1

            sticker = {"type": "message", "text": None, "reply_token": "s", "event_id": "sticker"}
            await bot.on_event(sticker)
            await bot.on_event(sticker)  # LINE 重送同一個事件
            assert phone.replies[-1] == ("s", [line.TEXT_ONLY]) and [t for t, _ in phone.replies].count("s") == 1

    with_db(test)


@needs_db
def test_expired_reply_token_falls_back_to_push():
    async def test(maker):
        async with world(maker) as (chat, fake, _):
            bot, phone, _ = setup(chat, Phone(fail_reply=True))
            fake.scripts = [["收到"]]
            await bot.on_event(msg("嗨"))
            assert phone.pushes == [["收到"]]

    with_db(test)


@needs_db
def test_without_hermes_line_says_so():
    async def test(maker):
        async with world(maker) as (chat, _, _):
            chat.deps.hermes_chat = None
            bot, phone, _ = setup(chat)
            await bot.on_event(msg("嗨"))
            assert phone.replies[-1][1] == [line.NO_HERMES] and await line_conversations(chat) == []

    with_db(test)


# ---- 送審卡片與按鈕（#149、#150）----

SEND = {"to": ["hr@abc.example"], "cc": [], "subject": "週五面試", "body": "我週五下午可以。"}


def postback(data):
    i = next(_ids)
    return {"type": "postback", "postback": data, "reply_token": f"tok{i}", "event_id": f"ev{i}"}


def approving(maker, sent):
    async def execute(a):
        sent.append(a.id)
        return f"gmail-{a.id}"

    return ApprovalStore(maker, execute=execute)


async def submit(store, run_id="run-1", subject="週五面試"):
    r = await store.request(conversation_id=None, run_id=run_id, action="send", key=f"send:hr@abc.example|{subject}",
                            summary=f"新信給 hr@abc.example，主旨「{subject}」", payload={**SEND, "subject": subject})
    async with store._maker() as s:
        return await s.get(Approval, r.id)


@needs_db
def test_the_run_cards_ride_along_with_the_reply():
    async def test(maker):
        async with world(maker) as (chat, fake, _):
            bot, phone, _ = setup(chat)
            asked = []

            async def cards(run_id):
                asked.append(run_id)
                return [approval_card(9, "n0nce-abc", "send", SEND).to_line()], ""

            bot.cards = cards
            fake.scripts = [["已送審，請按核准。"]]
            await bot.on_event(msg("寄信給 hr@abc.example"))
            assert phone.replies[-1][1] == ["已送審，請按核准。", "卡片 #9"] and len(asked) == 1

    with_db(test)


@needs_db
def test_cards_are_this_runs_pending_ones_and_overflow_points_to_the_web():
    async def test(maker):
        bot = LineChat(None, reply=None, push=None, approvals=ApprovalStore(maker))
        mine = [await submit(bot.approvals, subject=f"信 {i}") for i in range(3)]
        await submit(bot.approvals, run_id="other")
        flex, note = await bot.cards("run-1")
        assert [shown(m) for m in flex] == [f"卡片 #{a.id}" for a in mine[-line.MAX_CARDS:]]
        assert note == line.MORE_CARDS.format(n=1)
        assert parse_postback(buttons(flex[-1])["approve"]) == ("approve", mine[-1].id, mine[-1].nonce)

    with_db(test)


@needs_db
def test_approve_button_sends_once_and_says_so():
    async def test(maker):
        sent = []
        bot, phone = LineChat(None, reply=None, push=None, approvals=approving(maker, sent)), Phone()
        bot.reply, bot.push = phone.reply, phone.push
        a = await submit(bot.approvals)
        data = buttons(approval_card(a.id, a.nonce, a.action, a.payload).to_line())

        await bot.on_event(postback(data["approve"]))
        assert phone.replies[-1][1] == [f"#{a.id} 已寄出：新信給 hr@abc.example，主旨「週五面試」"]
        await bot.on_event(postback(data["approve"]))  # 再按一次：不重寄
        assert "目前已寄出" in phone.replies[-1][1][0] and sent == [a.id]
        async with maker() as s:
            assert (await s.get(Approval, a.id)).decided_via == "line"

    with_db(test)


@needs_db
def test_reject_and_forged_buttons_send_nothing():
    async def test(maker):
        sent = []
        bot, phone = LineChat(None, reply=None, push=None, approvals=approving(maker, sent)), Phone()
        bot.reply, bot.push = phone.reply, phone.push
        a = await submit(bot.approvals)

        await bot.on_event(postback(f"act=approve&id={a.id}&nonce=guessed"))
        assert phone.replies[-1][1] == ["這個按鈕已失效"]
        await bot.on_event(postback("act=edit&id=1&nonce=x"))
        assert phone.replies[-1][1] == [line.DEAD_BUTTON]
        await bot.on_event(postback(f"act=reject&id={a.id}&nonce={a.nonce}"))
        assert phone.replies[-1][1] == [f"#{a.id} 不寄了。"] and sent == []

    with_db(test)


def test_cards_take_room_from_the_text():
    flex = [{"type": "flex"}] * 2
    assert len(messages("段落\n\n" * 5000, line.MAX_MESSAGES - len(flex)) + flex) == line.MAX_MESSAGES
