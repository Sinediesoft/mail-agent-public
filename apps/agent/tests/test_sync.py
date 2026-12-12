"""P3-4：用 historyId 游標找新信、過期時補抓（決策 #35、#36）。"""

import asyncio
import json
import os
from datetime import UTC, datetime

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker

from agent.db.engine import make_engine
from agent.modules.mail.sync import (
    Cursor,
    DbCursorStore,
    HistoryExpired,
    MailSync,
    backfill_query,
    mcp_listers,
)

STARTED = datetime(2026, 12, 6, 1, 0, tzinfo=UTC)


class MemoryStore:
    def __init__(self, history_id=None):
        self.cursor = Cursor(history_id, STARTED) if history_id else None

    async def get(self):
        return self.cursor

    async def init(self, history_id):
        self.cursor = self.cursor or Cursor(history_id, STARTED)

    async def advance(self, history_id):
        self.cursor = Cursor(max(self.cursor.history_id, history_id), self.cursor.started_at)


def history_page(ids, history_id, token=None):
    page = {"history": [{"id": "1", "messagesAdded": [{"message": {"id": i, "threadId": i, "labelIds": ["INBOX"]}}]}
                        for i in ids], "historyId": str(history_id)}
    if token:
        page["nextPageToken"] = token
    return page


class Fake:
    def __init__(self, store, history=None, expired=False, search=None):
        self.store, self.history, self.expired, self.search = store, history or {}, expired, search or {}
        self.processed, self.history_calls, self.queries = [], [], []
        self.sync = MailSync(self.list_history, self.list_ids, store, self.process)

    async def list_history(self, start, token):
        self.history_calls.append((start, token))
        await asyncio.sleep(0)
        if self.expired:
            raise HistoryExpired("404")
        return self.history[token]

    async def list_ids(self, query, token):
        self.queries.append((query, token))
        return self.search[token]

    async def process(self, ids):
        self.processed.append(ids)


def test_first_push_only_sets_cursor():
    f = Fake(MemoryStore())
    asyncio.run(f.sync.on_push({"historyId": "100"}))
    assert f.store.cursor.history_id == 100
    assert f.history_calls == [] and f.processed == []


def test_push_lists_history_across_pages_and_advances_cursor():
    f = Fake(MemoryStore(100), history={
        "": history_page(["a1", "b2"], 130, token="p2"),
        "p2": history_page(["b2", "c3"], 130),  # 同一封信出現兩次只處理一次
    })
    asyncio.run(f.sync.on_push({"historyId": "120"}))
    assert f.history_calls == [(100, ""), (100, "p2")]
    assert f.processed == [["a1", "b2", "c3"]]
    assert f.store.cursor.history_id == 130  # 推到 history.list 回報的最新值


def test_old_or_duplicate_push_is_ignored():
    f = Fake(MemoryStore(200))
    asyncio.run(f.sync.on_push({"historyId": "150"}))
    asyncio.run(f.sync.on_push({"historyId": "200"}))
    assert f.history_calls == [] and f.store.cursor.history_id == 200


def test_push_with_no_new_inbox_mail():
    f = Fake(MemoryStore(100), history={"": {"historyId": "105"}})
    asyncio.run(f.sync.on_push({"historyId": "105"}))
    assert f.processed == [] and f.store.cursor.history_id == 105


def test_expired_cursor_falls_back_to_search():
    f = Fake(MemoryStore(100), expired=True, search={
        "": {"messages": [{"id": "x1"}, {"id": "x2"}], "nextPageToken": "t2"},
        "t2": {"messages": [{"id": "x3"}]},
    })
    asyncio.run(f.sync.on_push({"historyId": "900"}))
    assert f.processed == [["x1", "x2", "x3"]]
    assert [q for q, _ in f.queries] == [backfill_query(STARTED)] * 2
    assert f.store.cursor.history_id == 900


def test_backfill_query_bounds():
    q = backfill_query(STARTED)
    assert q == f"in:inbox -label:AI/已處理 after:{int(STARTED.timestamp())} newer_than:7d"


def test_backfill_before_first_push_does_nothing():
    f = Fake(MemoryStore())
    asyncio.run(f.sync.backfill({}))
    assert f.queries == []


def test_concurrent_pushes_run_one_at_a_time():
    f = Fake(MemoryStore(100), history={"": history_page(["a1"], 130)})

    async def go():
        await asyncio.gather(f.sync.on_push({"historyId": "120"}), f.sync.on_push({"historyId": "125"}))

    asyncio.run(go())
    # 第二個推播等第一個做完，看到游標已在 130，不再重查
    assert f.history_calls == [(100, "")]
    assert f.processed == [["a1"]]


def test_mcp_listers_translate_n8n_results():
    calls = []

    async def call(name, args):
        calls.append((name, args))
        if name == "list_history" and args["start_history_id"] == "1":
            raise RuntimeError("NodeOperationError: The resource you are requesting could not be found")
        if name == "list_history" and args["start_history_id"] == "2":
            raise RuntimeError("ECONNREFUSED")
        return json.dumps([{"historyId": "5"}])  # n8n 會把回應包成一個元素的陣列

    list_history, list_ids = mcp_listers(call)

    async def go():
        with pytest.raises(HistoryExpired):
            await list_history(1, "")
        with pytest.raises(RuntimeError, match="ECONNREFUSED"):
            await list_history(2, "")
        return await list_history(3, "tok"), await list_ids("in:inbox", "")

    page, ids = asyncio.run(go())
    assert page == {"historyId": "5"} and ids == {"historyId": "5"}
    assert calls[2] == ("list_history", {"start_history_id": "3", "page_token": "tok"})
    assert calls[3] == ("list_message_ids", {"query": "in:inbox", "page_token": ""})


@pytest.mark.skipif("AGENT_DB_PASSWORD" not in os.environ, reason="用 獨立測試資料庫才可執行")
def test_db_cursor_store_only_moves_forward():
    async def go():
        engine = make_engine()
        async with engine.connect() as conn:
            trans = await conn.begin()
            maker = async_sessionmaker(bind=conn, expire_on_commit=False, join_transaction_mode="create_savepoint")
            store = DbCursorStore(maker, mailbox="pytest")
            before = await store.get()
            await store.init(100)
            await store.init(50)  # 已經有游標就不覆蓋
            await store.advance(300)
            await store.advance(200)  # 不往回走
            after = await store.get()
            await trans.rollback()
        await engine.dispose()
        return before, after

    before, after = asyncio.run(go())
    assert before is None
    assert after.history_id == 300 and after.started_at.tzinfo is not None
