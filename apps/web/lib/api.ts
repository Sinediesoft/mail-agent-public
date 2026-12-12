// Python /api 的型別與呼叫（agent/core/api.py、chat.py）

export type Block =
  | { type: "text"; text: string }
  | { type: "thinking"; text: string }
  | { type: "tool_call"; id: string; name: string; arguments: Record<string, unknown> }
  | { type: "tool_result"; call_id: string; is_error: boolean; text: string };

export type StoredMessage = { id: number; run_id: string | null; role: "user" | "assistant"; blocks: Block[] };

export type RunInfo = {
  id: string;
  status: "running" | "done" | "stopped" | "error" | "interrupted";
  stop: string | null;
  mode: string | null;
  provider: string;
  model: string;
  steps: number;
  cost_usd: string;
  error: string | null;
};

export type ConversationSummary = {
  id: string;
  title: string;
  mode: string;
  model: string | null;
  channel: "web" | "line";
  updated_at: string;
  active_run: string | null;
};

export type Conversation = ConversationSummary & { messages: StoredMessage[]; runs: RunInfo[] };

export type PausedMail = { message_id: string; created_at: string };

// ---- 上下文檢視器（P5-5，決策 #57） ----

export type ContextStep = {
  run_id: string;
  step: number;
  provider: string;
  model: string;
  estimated: number;
  actual: number;
  limit: number | null;
  parts: Record<string, number>; // 粗估：system／tools／user／assistant／thinking／tool_calls／tool_results
};

export type ContextEditInfo = {
  id: number;
  run_id: string;
  step: number; // 清除或壓縮後送出的是這次執行的第幾步
  kind: "clear" | "compact";
  before: number;
  after: number;
  freed: number;
  summary: string | null;
  cleared: { name: string; arguments: Record<string, unknown> }[];
};

export type WorkNote = { key: string; note: string; updated_at: string };

// 每次帶入的記憶與情節（P6-3、P6-5；#105 依輪顯示）。step 0＝這輪開頭、-1＝search_episodes 查到的、其他＝讀信那一步
export type MemoryUseInfo = {
  run_id: string;
  step: number;
  call_id: string | null;
  memory_id: number | null;
  episode_id: number | null;
  reason: "vector" | "email" | "subject" | "sender" | "entity" | "search" | string;
  similarity: number | null;
  subject: string | null;
  content: string | null; // 已刪掉的是 null
  status: string | null;
};

// 送審（P7-1，#123）：每輪開頭附給模型的就是這些的狀態；payload 是核准後會寄出的內容（#150）
export type ApprovalStatus = "pending" | "approved" | "sent" | "rejected" | "expired" | "superseded" | "failed";
export type ApprovalPayload = { to: string[]; to_display?: string; cc: string[]; subject: string; body: string };
export type ApprovalInfo = {
  id: number;
  conversation_id: string | null;
  action: "reply" | "send";
  summary: string;
  payload: ApprovalPayload;
  status: ApprovalStatus;
  superseded_by: number | null;
  decided_via: "web" | "line" | null;
  error: string | null;
  expires_at: string;
  sent_at: string | null;
  created_at: string;
};

export type ContextPayload = {
  steps: ContextStep[];
  edits: ContextEditInfo[];
  notes: WorkNote[];
  memories: MemoryUseInfo[];
  approvals: ApprovalInfo[];
};

export type MenuModel = {
  examples?: string[];
  provider: string;
  model_id: string;
  label: string;
  selectable: boolean;
  note: string | null;
};

export type ModeOption = {
  id: string;
  label: string;
  available: boolean;
  model: { provider: string; model_id: string; label: string; via: string | null } | null;
};

/** default_model：新對話沒選過模型時用的 provider/model_id；沒有就用 default_mode。 */
export type ModelsPayload = {
  default_mode: string;
  default_model?: string;
  modes: ModeOption[];
  models: MenuModel[];
  capped?: boolean;
};

// ---- 設定頁（agent/core/settings.py） ----

export type ProviderStatus = {
  name: string;
  label: string;
  needs_key: boolean;
  key_hint: string | null; // 只有末 4 碼，金鑰本身不會傳到前端
  status: "connected" | "error" | "not_configured" | "unknown";
  error: string | null;
  checked_at: string | null;
  last_connected_at: string | null;
  models: number;
};

export type SettingsModel = MenuModel & {
  context_window: number | null;
  vision: boolean | null;
  thinking: boolean | null;
  price: { input: string; output: string } | null;
};

export type ModeCore = { candidates: [string, string][]; effort: string | null; fallback: string | null };
export type ModeSetting = ModeCore & { id: string; label: string; customized: boolean; default: ModeCore };

export type Budget = {
  chat_max_steps: number;
  chat_max_cost_usd: string;
  triage_daily_usd: string;
  monthly_usd: string | null;
};

export type SettingsPayload = {
  providers: ProviderStatus[];
  models: SettingsModel[];
  modes: ModeSetting[];
  auto: Record<string, string>;
  efforts: string[];
  budget: Budget;
  budget_defaults: Budget;
};

export type UsagePayload = {
  days: { date: string; by_purpose: Record<string, string> }[];
  month: {
    start: string;
    spent: string;
    cap: string | null;
    capped: boolean;
    by_purpose: Record<string, string>;
    by_model: { provider: string; model: string; calls: number; input: number; output: number; cost: string }[];
  };
};

// ---- 記憶頁（agent/core/memory.py、episodes.py、modules/mail/procedural.py） ----

export type RuleCondition = { sender: string | null; subject: string | null; category: string | null; sensitive: boolean };

export type MemoryEntry = {
  id: number;
  layer: "semantic" | "procedural";
  subject: string;
  content: string;
  emails: string[];
  rule: RuleCondition | null;
  status: "candidate" | "confirmed" | "muted" | "archived"; // archived 只會出現在 memoryCurrent
  source_type: string; // user（使用者說的）／model（模型提的）
  source_ref: string | null; // conversation:<id>／episode:<對話 id>
  replaces_id: number | null;
  use_count: number;
  last_used_at: string | null;
  created_at: string;
  updated_at: string;
};

export type MemoryEdit =
  | { layer: "semantic"; subject: string; content: string; emails: string[] }
  | { layer: "procedural"; sender: string | null; subject_keyword: string | null; category: string | null; sensitive: boolean };

export type EpisodeEntry = {
  id: number;
  summary: string;
  entities: string[];
  conversation_id: string | null;
  occurred_at: string;
  tainted: boolean; // 摘要的對話讀過信件等外部內容
  muted: boolean;
  use_count: number;
  last_used_at: string | null;
  provider: string;
  model: string;
};

export type FeedbackEntry = {
  id: number;
  message_id: string;
  sender: string | null;
  subject: string | null;
  from_category: string | null;
  to_category: string;
  source: "chat" | "gmail";
  status: "candidate" | "confirmed";
  conversation_id: string | null;
  created_at: string;
};

export type MemoryCurrent = { id: number; item: MemoryEntry | null; ended: "reject" | "delete" | "undo" | string | null };

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, {
    ...init,
    headers: init?.body ? { "Content-Type": "application/json", ...init.headers } : init?.headers,
  });
  if (res.status === 204) return undefined as T;
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map((d: { msg?: string }) => d.msg).join("；") : data.detail;
    throw new ApiError(res.status, data.error ?? detail ?? `HTTP ${res.status}`);
  }
  return data as T;
}

export const api = {
  models: () => call<ModelsPayload>("/models"),
  conversations: () => call<{ conversations: ConversationSummary[] }>("/conversations").then((d) => d.conversations),
  conversation: (id: string) => call<Conversation>(`/conversations/${id}`),
  context: (id: string) => call<ContextPayload>(`/conversations/${id}/context`),
  create: (body: { mode?: string; model?: string | null }) =>
    call<ConversationSummary>("/conversations", { method: "POST", body: JSON.stringify(body) }),
  update: (id: string, body: { title?: string; mode?: string; model?: string; clear_model?: boolean }) =>
    call<ConversationSummary>(`/conversations/${id}`, { method: "PATCH", body: JSON.stringify(body) }),
  remove: (id: string) => call<void>(`/conversations/${id}`, { method: "DELETE" }),
  send: (id: string, text: string) =>
    call<{ run_id: string; provider: string; model: string; mode: string | null }>(`/conversations/${id}/messages`, {
      method: "POST",
      body: JSON.stringify({ text }),
    }),
  stop: (runId: string) => call<{ stopped: boolean }>(`/runs/${runId}/stop`, { method: "POST" }),
  settings: () => call<SettingsPayload>("/settings"),
  refreshProviders: () =>
    call<{ providers: ProviderStatus[] }>("/settings/providers/refresh", { method: "POST" }),
  saveMode: (id: string, body: ModeCore) =>
    call<SettingsPayload>(`/settings/modes/${id}`, { method: "PUT", body: JSON.stringify(body) }),
  resetMode: (id: string) => call<SettingsPayload>(`/settings/modes/${id}`, { method: "DELETE" }),
  saveBudget: (body: Budget) => call<SettingsPayload>("/settings/budget", { method: "PUT", body: JSON.stringify(body) }),
  usage: (days = 30) => call<UsagePayload>(`/usage?days=${days}`),
  memories: () => call<{ items: MemoryEntry[] }>("/memories").then((d) => d.items),
  // 對話內確認卡（#103）：ID 現在的版本，不在了就是最後的動作
  memoryCurrent: (ids: number[]) =>
    call<{ items: MemoryCurrent[] }>(`/memories/current?ids=${ids.join(",")}`).then((d) => d.items),
  memoryAction: (id: number, action: "confirm" | "reject" | "undo" | "mute" | "unmute") =>
    call<void>(`/memories/${id}/${action}`, { method: "POST" }),
  editMemory: (id: number, body: MemoryEdit) =>
    call<{ id: number }>(`/memories/${id}`, { method: "PUT", body: JSON.stringify(body) }),
  deleteMemory: (id: number) => call<void>(`/memories/${id}`, { method: "DELETE" }),
  episodes: () => call<{ items: EpisodeEntry[] }>("/episodes").then((d) => d.items),
  episodeAction: (id: number, action: "mute" | "unmute") => call<void>(`/episodes/${id}/${action}`, { method: "POST" }),
  deleteEpisode: (id: number) => call<void>(`/episodes/${id}`, { method: "DELETE" }),
  feedback: () => call<{ items: FeedbackEntry[] }>("/feedback").then((d) => d.items),
  pausedMail: () => call<{ items: PausedMail[] }>("/mail/paused").then((d) => d.items),
  completePausedMail: (id: string) => call<{ completed: boolean }>(`/mail/paused/${id}/complete`, { method: "POST" }),
  // 最近 200 筆送審（新的在前）：對話裡的核准卡、待核准頁、側欄數字共用
  approvals: () => call<{ items: ApprovalInfo[] }>("/approvals").then((d) => d.items),
  approvalAction: (id: number, action: "approve" | "reject" | "retry") =>
    call<ApprovalInfo>(`/approvals/${id}/${action}`, { method: "POST" }),
  feedbackAction: (id: number, action: "confirm" | "reject") => call<void>(`/feedback/${id}/${action}`, { method: "POST" }),
  deleteFeedback: (id: number) => call<void>(`/feedback/${id}`, { method: "DELETE" }),
};
