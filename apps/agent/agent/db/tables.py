"""資料表定義（企劃書 §14）。結構變更一律透過 Alembic migration。"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Identity,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

EMBED_DIM = 1024  # bge-m3


class Base(DeclarativeBase):
    pass


class Provider(Base):
    """供應商連線狀態；金鑰目前在 secrets.env，P4 設定頁再加加密欄位（決策 #20）。"""

    __tablename__ = "providers"

    name: Mapped[str] = mapped_column(String(32), primary_key=True)
    status: Mapped[str] = mapped_column(String(16))  # connected／error／not_configured
    last_error: Mapped[str | None] = mapped_column(Text)
    checked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    last_connected_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class RegisteredModel(Base):
    """列表 API 看過的模型；這次沒出現就標 available=false，不刪除（用量紀錄還會指到它）。"""

    __tablename__ = "model_registry"

    provider: Mapped[str] = mapped_column(String(32), ForeignKey("providers.name"), primary_key=True)
    model_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    display_name: Mapped[str] = mapped_column(Text)
    context_window: Mapped[int | None] = mapped_column(Integer)
    max_output: Mapped[int | None] = mapped_column(Integer)
    supports_tools: Mapped[bool | None] = mapped_column(Boolean)
    supports_vision: Mapped[bool | None] = mapped_column(Boolean)
    supports_thinking: Mapped[bool | None] = mapped_column(Boolean)
    available: Mapped[bool] = mapped_column(Boolean)
    raw: Mapped[dict[str, Any]] = mapped_column(JSONB)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class UsageLog(Base):
    """每次模型呼叫一筆（企劃書 §14、決策 #22），費用在寫入時用當下價格算好。"""

    __tablename__ = "usage_log"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)
    provider: Mapped[str] = mapped_column(String(32))
    model: Mapped[str] = mapped_column(String(128))
    purpose: Mapped[str] = mapped_column(String(16))
    streamed: Mapped[bool] = mapped_column(Boolean)
    status: Mapped[str] = mapped_column(String(8))  # ok／error
    error: Mapped[str | None] = mapped_column(Text)
    stop_reason: Mapped[str | None] = mapped_column(String(16))
    input_tokens: Mapped[int] = mapped_column(Integer)  # 不含快取命中
    output_tokens: Mapped[int] = mapped_column(Integer)  # 含思考
    cache_read_tokens: Mapped[int] = mapped_column(Integer)
    cache_write_tokens: Mapped[int] = mapped_column(Integer)
    cost_usd: Mapped[Decimal | None] = mapped_column(Numeric(12, 6))  # None＝目錄裡沒有價格
    latency_ms: Mapped[int] = mapped_column(Integer)


class ToolCall(Base):
    """每次工具呼叫一筆，包括被權限閘擋下的（決策 #31）。arguments 可能含信件內容，只存在本機資料庫。"""

    __tablename__ = "tool_calls"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)
    run_id: Mapped[str | None] = mapped_column(String(64), index=True)
    purpose: Mapped[str] = mapped_column(String(32))
    tool: Mapped[str] = mapped_column(String(64))
    level: Mapped[str | None] = mapped_column(String(16))  # None＝未登記的工具
    arguments: Mapped[dict[str, Any]] = mapped_column(JSONB)
    status: Mapped[str] = mapped_column(String(16))  # ok／denied／invalid／error／needs_approval
    error: Mapped[str | None] = mapped_column(Text)
    result_chars: Mapped[int] = mapped_column(Integer)
    latency_ms: Mapped[int] = mapped_column(Integer)


class MailSyncState(Base):
    """Gmail 同步游標（決策 #35）：上次處理到的 historyId，只往前推；started_at＝啟用時間，補抓的下限（決策 #36）。"""

    __tablename__ = "mail_sync_state"

    mailbox: Mapped[str] = mapped_column(String(64), primary_key=True)
    history_id: Mapped[int] = mapped_column(BigInteger)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class EmailRecord(Base):
    """信件索引（企劃書 §14、決策 #38）：自動判讀處理過的每封信一筆。summary 由模型從不可信內容產生，再交給模型時仍要標成不可信。"""

    __tablename__ = "emails"

    message_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    thread_id: Mapped[str | None] = mapped_column(String(32))
    sender: Mapped[str | None] = mapped_column(Text)
    subject: Mapped[str | None] = mapped_column(Text)
    received_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    has_unsubscribe: Mapped[bool] = mapped_column(Boolean, default=False)
    summary: Mapped[str | None] = mapped_column(Text)
    # 主旨＋本文開頭的向量（P6-4）：判讀時找相似的修正範例；P6-4 之前的信沒有，要用時才補
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBED_DIM))
    embed_model: Mapped[str | None] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16), default="pending")  # pending／done／failed／gone
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ClassificationRecord(Base):
    """判讀結果（決策 #32、#37、#39）：同一封信可以有多筆（重判、評估比較），最新一筆是現行分類。"""

    __tablename__ = "classifications"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    message_id: Mapped[str] = mapped_column(String(32), ForeignKey("emails.message_id"), index=True)
    category: Mapped[str] = mapped_column(String(16))
    sensitive: Mapped[bool] = mapped_column(Boolean)
    sensitive_reason: Mapped[str | None] = mapped_column(Text)
    classifier: Mapped[str] = mapped_column(String(32))  # llm／jev／user（使用者改的）…
    provider: Mapped[str | None] = mapped_column(String(32))
    model: Mapped[str | None] = mapped_column(String(128))
    confidence: Mapped[Decimal | None] = mapped_column(Numeric(5, 4))
    rule_id: Mapped[int | None] = mapped_column(BigInteger)  # 套用的分類規則（P6-4）；不設外鍵，規則刪掉後還看得出來
    labeled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Conversation(Base):
    """對話（P4-1；LINE 也用同一張表，#130）。mode＝模式（fast／balanced／deep／local／auto）；model 有值時表示指定模型（provider/model_id），優先於模式。"""

    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    title: Mapped[str] = mapped_column(Text, default="新對話")
    mode: Mapped[str] = mapped_column(String(32))
    model: Mapped[str | None] = mapped_column(String(160))
    channel: Mapped[str] = mapped_column(String(16), default="web", server_default="web")  # web／line（#130）
    # 使用者刪掉這段的情節時，摘要寫到的最後一則訊息（P6-6，#102）；之後只摘要這則以後的新訊息
    episode_cut: Mapped[int | None] = mapped_column(BigInteger)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)


class ConversationMessage(Base):
    """對話裡的每一則訊息，content 是內部格式 Message 的 JSON（providers/messages.py）。
    text 只有使用者親手打的訊息才有（content 裡另外帶了現在時間等前綴）。"""

    __tablename__ = "conversation_messages"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(String(32), ForeignKey("conversations.id", ondelete="CASCADE"), index=True)
    run_id: Mapped[str | None] = mapped_column(String(32), index=True)
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)
    text: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ChatRun(Base):
    """一次執行（決策 #33、#46）：使用者送出一句話到 Agent 停下為止。status：running／done／stopped／error／interrupted。"""

    __tablename__ = "runs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(String(32), ForeignKey("conversations.id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(String(16))
    stop: Mapped[str | None] = mapped_column(String(16))  # loop 的停止原因：done／max_steps／budget…
    mode: Mapped[str | None] = mapped_column(String(32))
    provider: Mapped[str] = mapped_column(String(32))
    model: Mapped[str] = mapped_column(String(128))
    steps: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(12, 6), default=0)
    error: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ModelMode(Base):
    """設定頁改過的模式（決策 #23、#49）；沒有列的模式用程式裡的預設值，刪掉這列＝還原預設。"""

    __tablename__ = "model_modes"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)  # fast／balanced／deep／local
    candidates: Mapped[list[Any]] = mapped_column(JSONB)  # [[provider, model_id], ...]，依序備援
    effort: Mapped[str | None] = mapped_column(String(16))
    fallback: Mapped[str | None] = mapped_column(String(32))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class Setting(Base):
    """其他可在設定頁調整的值（決策 #49）：key＝設定名稱，value＝整組 JSON；沒有列就用程式預設值。"""

    __tablename__ = "settings"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[dict[str, Any]] = mapped_column(JSONB)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class ContextSnapshot(Base):
    """每一步送出的上下文大小（P5-1）：呼叫前的估計、供應商回報的實際值、上限、各區塊粗估。
    估計與實際的差距用來校正估算；P5-5 上下文檢視器也讀這張表。"""

    __tablename__ = "context_snapshots"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    run_id: Mapped[str] = mapped_column(String(32), ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    step: Mapped[int] = mapped_column(Integer)
    provider: Mapped[str] = mapped_column(String(32))
    model: Mapped[str] = mapped_column(String(128))
    estimated_tokens: Mapped[int] = mapped_column(Integer)
    actual_tokens: Mapped[int] = mapped_column(Integer)
    limit_tokens: Mapped[int | None] = mapped_column(Integer)
    parts: Mapped[dict[str, Any]] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ContextEditRecord(Base):
    """一次清除舊工具結果（P5-2，決策 #53）或摘要壓縮（P5-3，決策 #54）。對話的訊息保留原文；
    送給模型前照 id 順序套用這些紀錄，每次重現的內容才會一模一樣。
    thinking_upto、keep_from 是套用到這筆之前的結果上的訊息位置（含補過的訊息）。"""

    __tablename__ = "context_edits"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(String(32), ForeignKey("conversations.id", ondelete="CASCADE"), index=True)
    run_id: Mapped[str] = mapped_column(String(32), ForeignKey("runs.id", ondelete="CASCADE"))
    step: Mapped[int] = mapped_column(Integer)
    kind: Mapped[str] = mapped_column(String(16), server_default="clear")  # clear／compact
    cleared: Mapped[list[Any]] = mapped_column(JSONB)  # [[工具呼叫 ID, 替代文字], ...]；compact 時是空的
    summary: Mapped[str | None] = mapped_column(Text)
    keep_from: Mapped[int | None] = mapped_column(Integer)
    thinking_upto: Mapped[int] = mapped_column(Integer)
    freed_tokens: Mapped[int] = mapped_column(Integer)
    before_tokens: Mapped[int] = mapped_column(Integer)
    after_tokens: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class WorkNote(Base):
    """工作筆記（P5-6，決策 #64–#68）：一段對話一份，模型用 save_notes 寫；同 key 覆蓋。"""

    __tablename__ = "work_notes"

    conversation_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("conversations.id", ondelete="CASCADE"), primary_key=True)
    key: Mapped[str] = mapped_column(String(100), primary_key=True)
    note: Mapped[str] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


# ---- 長期記憶（P6，企劃書 §06、§14；決策 #75–#77）----
# 單人設計：沒有使用者欄位，多人使用時要全系統一起加（#77）



class MemoryItem(Base):
    """語意與程序記憶。聯絡人的事也存這裡，用 emails 標相關的人（#76）。"""

    __tablename__ = "memory_items"
    __table_args__ = (
        CheckConstraint("layer IN ('semantic', 'procedural')", name="memory_items_layer"),
        CheckConstraint("status IN ('candidate', 'confirmed', 'muted', 'archived')", name="memory_items_status"),
        Index("memory_items_embedding", "embedding", postgresql_using="hnsw",
              postgresql_ops={"embedding": "vector_cosine_ops"}),
        Index("memory_items_emails", "emails", postgresql_using="gin"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    layer: Mapped[str] = mapped_column(String(16))
    subject: Mapped[str] = mapped_column(String(200))
    content: Mapped[str] = mapped_column(Text)
    emails: Mapped[list[str]] = mapped_column(ARRAY(String(320)), server_default="{}")
    # candidate 待確認、confirmed 生效、muted 不要再提（不主動用）、archived 封存
    status: Mapped[str] = mapped_column(String(16), index=True)
    confidence: Mapped[float | None] = mapped_column(Numeric(3, 2))
    source_type: Mapped[str] = mapped_column(String(16))  # user（使用者親口說）／email（信件推論）…
    source_ref: Mapped[str | None] = mapped_column(String(200))  # 對話或信件 ID
    # 要取代的舊記憶（#81）：生效時舊的改成 archived，撤銷時恢復
    replaces_id: Mapped[int | None] = mapped_column(BigInteger, ForeignKey("memory_items.id", ondelete="SET NULL"))
    # 程序記憶的分類規則（P6-4，#87）：{"sender", "subject", "category"} 或 {"sender", "subject", "sensitive": true}
    rule: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True))  # 沒有規則存 SQL NULL，不是 JSON null
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBED_DIM))
    embed_model: Mapped[str] = mapped_column(String(64))
    use_count: Mapped[int] = mapped_column(Integer, server_default="0")
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Episode(Base):
    """情節記憶：做過的事，例如「12/3 擬了給王經理的回信」（P6-5，決策 #92–#98）。
    一段對話一筆，對話再聊就重寫；last_message_id 是寫到哪則訊息。tainted＝那段對話讀過外部內容（#78）。"""

    __tablename__ = "episodes"
    __table_args__ = (
        Index("episodes_embedding", "embedding", postgresql_using="hnsw",
              postgresql_ops={"embedding": "vector_cosine_ops"}),
        Index("episodes_entities", "entities", postgresql_using="gin"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    summary: Mapped[str] = mapped_column(Text)
    entities: Mapped[list[str]] = mapped_column(ARRAY(String(320)), server_default="{}")  # 人名、公司、寄件人 email
    conversation_id: Mapped[str | None] = mapped_column(
        String(32), ForeignKey("conversations.id", ondelete="SET NULL"), unique=True)
    last_message_id: Mapped[int] = mapped_column(BigInteger)
    tainted: Mapped[bool] = mapped_column(Boolean, server_default="false")
    muted: Mapped[bool] = mapped_column(Boolean, server_default="false")  # 不要再提：不自動帶，查詢還找得到（#102）
    provider: Mapped[str] = mapped_column(String(32))  # 誰寫的摘要（#96）
    model: Mapped[str] = mapped_column(String(128))
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))  # 對話最後一則訊息的時間
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBED_DIM))
    embed_model: Mapped[str] = mapped_column(String(64))
    use_count: Mapped[int] = mapped_column(Integer, server_default="0")
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class MemoryEvent(Base):
    """記憶稽核：每次新增、修改、刪除都記一筆。memory_id 不設外鍵，記憶刪掉後紀錄還在。"""

    __tablename__ = "memory_events"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    memory_id: Mapped[int] = mapped_column(BigInteger, index=True)
    action: Mapped[str] = mapped_column(String(16))  # propose／confirm／update／mute／archive／delete…
    before: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    after: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    actor: Mapped[str] = mapped_column(String(16))  # user／model／system
    reason: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class MemoryUse(Base):
    """每次注入了哪筆記憶（P6-3，決策 #86）或哪筆情節（P6-5）。step 0 是這輪開頭，其他是讀信那一步附上的。
    memory_id、episode_id 不設外鍵：刪掉後還看得出當時用過。"""

    __tablename__ = "memory_uses"
    __table_args__ = (
        CheckConstraint("(memory_id IS NULL) <> (episode_id IS NULL)", name="memory_uses_one_target"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(String(32), ForeignKey("conversations.id", ondelete="CASCADE"),
                                                 index=True)
    run_id: Mapped[str] = mapped_column(String(32))
    step: Mapped[int] = mapped_column(Integer)
    call_id: Mapped[str | None] = mapped_column(String(200))  # 讀信時附上的：哪個工具呼叫
    memory_id: Mapped[int | None] = mapped_column(BigInteger, index=True)
    episode_id: Mapped[int | None] = mapped_column(BigInteger, index=True)
    reason: Mapped[str] = mapped_column(String(16))  # vector／email／subject／sender；情節是 vector／entity
    similarity: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ClassificationFeedback(Base):
    """使用者改過的分類（P6-4，#89–#91）：判讀新信時拿最像的幾筆當參考。
    對話裡改的，讀過信的對話先待確認；Gmail 手動改標籤的直接生效。"""

    __tablename__ = "classification_feedback"
    __table_args__ = (
        CheckConstraint("status IN ('candidate', 'confirmed')", name="classification_feedback_status"),
        CheckConstraint("source IN ('chat', 'gmail')", name="classification_feedback_source"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    message_id: Mapped[str] = mapped_column(String(32), ForeignKey("emails.message_id", ondelete="CASCADE"),
                                            index=True)
    sender: Mapped[str | None] = mapped_column(String(320), index=True)  # 寄件人 email（小寫）
    from_category: Mapped[str | None] = mapped_column(String(16))
    to_category: Mapped[str] = mapped_column(String(16))
    source: Mapped[str] = mapped_column(String(8))
    status: Mapped[str] = mapped_column(String(16))
    conversation_id: Mapped[str | None] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Approval(Base):
    """需核准動作的送審紀錄（P7-1，企劃書 §10、決策 #120–#123）。payload 是送審當下凍結的內容，執行器照它送，
    不再問模型。同一件事（key）同時最多一筆未結案（pending／approved），由部分唯一索引擋住。
    conversation_id 不設外鍵：對話刪掉後紀錄還在，「未核准寄出 0 封」查得到。"""

    __tablename__ = "approvals"
    __table_args__ = (
        CheckConstraint("action IN ('reply', 'send')", name="approvals_action"),
        CheckConstraint("status IN ('pending', 'approved', 'sent', 'rejected', 'expired', 'superseded', 'failed')",
                        name="approvals_status"),
        Index("approvals_one_open", "key", unique=True, postgresql_where="status IN ('pending', 'approved')"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    conversation_id: Mapped[str | None] = mapped_column(String(32), index=True)
    run_id: Mapped[str | None] = mapped_column(String(32))
    action: Mapped[str] = mapped_column(String(16))  # reply 回信／send 新信
    key: Mapped[str] = mapped_column(String(400))  # 同一件事：回信是對話串，新信是收件人＋主旨（#122）
    summary: Mapped[str] = mapped_column(Text)  # 給人和模型看的一行：回信給誰、主旨
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB)
    status: Mapped[str] = mapped_column(String(16), index=True)
    reported_status: Mapped[str | None] = mapped_column(String(16))  # 上次在送審狀態區塊告訴模型的狀態（#123）
    nonce: Mapped[str] = mapped_column(String(32))  # LINE 按鈕帶的一次性值（P7-3）
    superseded_by: Mapped[int | None] = mapped_column(BigInteger)
    decided_via: Mapped[str | None] = mapped_column(String(8))  # line／web
    error: Mapped[str | None] = mapped_column(Text)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    sent_message_id: Mapped[str | None] = mapped_column(String(32))  # 寄出那封的 Gmail ID（P7-2）
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ApprovalEvent(Base):
    """送審稽核：每次狀態變動一筆。approval_id 不設外鍵。"""

    __tablename__ = "approval_events"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    approval_id: Mapped[int] = mapped_column(BigInteger, index=True)
    event: Mapped[str] = mapped_column(String(16))  # request／approve／reject／expire／supersede／sent／fail／retry
    before: Mapped[str | None] = mapped_column(String(16))
    after: Mapped[str] = mapped_column(String(16))
    actor: Mapped[str] = mapped_column(String(16))  # user／model／system
    detail: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
