"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  ArrowDown,
  ArrowLeft,
  ArrowUp,
  CheckCircle2,
  CircleDashed,
  Loader2,
  RefreshCw,
  X,
  XCircle,
} from "lucide-react";
import Link from "next/link";
import { useState, type ReactNode } from "react";
import {
  api,
  type Budget,
  type ModeCore,
  type ModeSetting,
  type ProviderStatus,
  type SettingsModel,
  type SettingsPayload,
} from "@/lib/api";
import { cn } from "@/lib/cn";
import { DailyCostChart, PURPOSE_LABELS, usd } from "./usage-chart";

const EFFORT_LABELS: Record<string, string> = { low: "低", medium: "中", high: "高", xhigh: "很高", max: "最高" };
const STATUS: Record<ProviderStatus["status"], { label: string; icon: ReactNode; cls: string }> = {
  connected: { label: "已連線", icon: <CheckCircle2 className="size-4" />, cls: "text-ok" },
  error: { label: "連線失敗", icon: <XCircle className="size-4" />, cls: "text-danger" },
  not_configured: { label: "未設定金鑰", icon: <CircleDashed className="size-4" />, cls: "text-muted" },
  unknown: { label: "尚未偵測", icon: <CircleDashed className="size-4" />, cls: "text-muted" },
};
const KEY_NAMES: Record<string, string> = { anthropic: "ANTHROPIC_API_KEY", gemini: "GEMINI_API_KEY" };

function time(iso: string | null) {
  if (!iso) return "—";
  return new Date(iso).toLocaleString("zh-TW", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

export function Section({ title, desc, action, children }: { title: string; desc?: ReactNode; action?: ReactNode; children: ReactNode }) {
  return (
    <section className="rounded-2xl border border-line bg-panel p-5">
      <div className="mb-4 flex items-start gap-3">
        <div className="min-w-0 flex-1">
          <h2 className="font-semibold">{title}</h2>
          {desc && <div className="mt-1 text-sm text-muted">{desc}</div>}
        </div>
        {action}
      </div>
      {children}
    </section>
  );
}

export function Button({ className, ...props }: React.ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      type="button"
      {...props}
      className={cn(
        "inline-flex items-center gap-1.5 rounded-lg border border-line px-3 py-1.5 text-sm enabled:hover:bg-bg disabled:opacity-45",
        className,
      )}
    />
  );
}

export function Primary({ className, ...props }: React.ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      type="button"
      {...props}
      className={cn(
        "inline-flex items-center gap-1.5 rounded-lg bg-accent px-3 py-1.5 text-sm text-accent-fg disabled:opacity-40",
        className,
      )}
    />
  );
}

// ---- 供應商（決策 #48：只看不改） ----

function Providers({ providers }: { providers: ProviderStatus[] }) {
  const qc = useQueryClient();
  const refresh = useMutation({
    mutationFn: api.refreshProviders,
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["settings"] });
      qc.invalidateQueries({ queryKey: ["models"] });
    },
  });
  return (
    <Section
      title="模型供應商"
      desc={
        <>
          金鑰只存在這台 Mac 的 secrets.env，網頁只顯示末 4 碼。換金鑰：在終端機執行{" "}
          <code className="rounded bg-code px-1">./infra/set-secret.sh 名稱</code>，再按「重新偵測」。
        </>
      }
      action={
        <Button onClick={() => refresh.mutate()} disabled={refresh.isPending}>
          <RefreshCw className={cn("size-4", refresh.isPending && "animate-spin")} />
          {refresh.isPending ? "偵測中…" : "重新偵測"}
        </Button>
      }
    >
      {refresh.error && <div className="mb-3 text-sm text-danger">偵測失敗：{refresh.error.message}</div>}
      <div className="grid gap-3 sm:grid-cols-3">
        {providers.map((p) => {
          const s = STATUS[p.status];
          return (
            <div key={p.name} className="rounded-xl border border-line p-3 text-sm">
              <div className="font-medium">{p.label}</div>
              <div className={cn("mt-1 flex items-center gap-1.5", s.cls)}>
                {s.icon}
                {s.label}
              </div>
              <dl className="mt-2 space-y-0.5 text-xs text-muted">
                <div className="flex gap-2">
                  <dt>金鑰</dt>
                  <dd className="ml-auto font-mono">
                    {p.needs_key ? (p.key_hint ?? `未設定（${KEY_NAMES[p.name]}）`) : "不需要（本機）"}
                  </dd>
                </div>
                <div className="flex gap-2">
                  <dt>可用模型</dt>
                  <dd className="ml-auto">{p.models} 個</dd>
                </div>
                <div className="flex gap-2">
                  <dt>上次檢查</dt>
                  <dd className="ml-auto">{time(p.checked_at)}</dd>
                </div>
                {p.status !== "connected" && p.last_connected_at && (
                  <div className="flex gap-2">
                    <dt>上次連上</dt>
                    <dd className="ml-auto">{time(p.last_connected_at)}</dd>
                  </div>
                )}
              </dl>
              {p.error && <div className="mt-2 text-xs break-all text-danger">{p.error}</div>}
            </div>
          );
        })}
      </div>
    </Section>
  );
}

// ---- 模式與備援 ----

function same(a: ModeCore, b: ModeCore) {
  return JSON.stringify([a.candidates, a.effort, a.fallback]) === JSON.stringify([b.candidates, b.effort, b.fallback]);
}

function ModeEditor({ mode, modes, models }: { mode: ModeSetting; modes: ModeSetting[]; models: SettingsModel[] }) {
  const qc = useQueryClient();
  const saved: ModeCore = { candidates: mode.candidates, effort: mode.effort, fallback: mode.fallback };
  const [draft, setDraft] = useState<ModeCore>(saved);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const local = mode.id === "local";
  const byKey = new Map(models.map((m) => [`${m.provider}/${m.model_id}`, m]));
  const addable = models.filter(
    (m) => (!local || m.provider === "ollama") && !draft.candidates.some(([p, id]) => p === m.provider && id === m.model_id),
  );

  const move = (i: number, d: number) => {
    const c = [...draft.candidates];
    [c[i], c[i + d]] = [c[i + d], c[i]];
    setDraft({ ...draft, candidates: c });
  };

  async function run(fn: () => Promise<SettingsPayload>) {
    setBusy(true);
    setError(null);
    try {
      qc.setQueryData(["settings"], await fn());
      qc.invalidateQueries({ queryKey: ["models"] });
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const dirty = !same(draft, saved);
  return (
    <div className="rounded-xl border border-line p-4">
      <div className="flex items-center gap-2">
        <div className="font-medium">{mode.label}</div>
        {mode.customized && <span className="rounded bg-soft px-1.5 py-0.5 text-xs text-accent">已自訂</span>}
      </div>
      <ol className="mt-3 space-y-1.5">
        {draft.candidates.map(([p, id], i) => {
          const m = byKey.get(`${p}/${id}`);
          return (
            <li key={`${p}/${id}`} className="flex items-center gap-2 rounded-lg bg-bg px-2 py-1.5 text-sm">
              <span className="w-5 text-center text-xs text-muted">{i + 1}</span>
              <span className={cn("truncate", m && !m.selectable && "text-muted line-through")}>{m?.label ?? id}</span>
              <span className="shrink-0 text-xs text-muted">{m?.note ?? p}</span>
              <span className="ml-auto flex shrink-0">
                <IconButton label="往前" disabled={i === 0} onClick={() => move(i, -1)}>
                  <ArrowUp className="size-3.5" />
                </IconButton>
                <IconButton label="往後" disabled={i === draft.candidates.length - 1} onClick={() => move(i, 1)}>
                  <ArrowDown className="size-3.5" />
                </IconButton>
                <IconButton
                  label="移除"
                  disabled={draft.candidates.length === 1}
                  onClick={() => setDraft({ ...draft, candidates: draft.candidates.filter((_, j) => j !== i) })}
                >
                  <X className="size-3.5" />
                </IconButton>
              </span>
            </li>
          );
        })}
      </ol>
      <div className="mt-3 grid gap-2 text-sm sm:grid-cols-3">
        <label className="flex flex-col gap-1">
          <span className="text-xs text-muted">加入模型（排在最後）</span>
          <select
            value=""
            onChange={(e) => {
              const [p, ...rest] = e.target.value.split("/");
              if (p) setDraft({ ...draft, candidates: [...draft.candidates, [p, rest.join("/")]] });
            }}
            className="rounded-lg border border-line bg-panel px-2 py-1.5"
            disabled={addable.length === 0}
          >
            <option value="">{addable.length ? "選擇…" : "沒有可加的模型"}</option>
            {addable.map((m) => (
              <option key={`${m.provider}/${m.model_id}`} value={`${m.provider}/${m.model_id}`}>
                {m.label}（{m.note ?? m.provider}）
              </option>
            ))}
          </select>
        </label>
        <label className="flex flex-col gap-1">
          <span className="text-xs text-muted">思考程度</span>
          <select
            value={draft.effort ?? ""}
            onChange={(e) => setDraft({ ...draft, effort: e.target.value || null })}
            className="rounded-lg border border-line bg-panel px-2 py-1.5"
          >
            <option value="">不指定</option>
            {Object.entries(EFFORT_LABELS).map(([k, v]) => (
              <option key={k} value={k}>
                {v}（{k}）
              </option>
            ))}
          </select>
        </label>
        <label className="flex flex-col gap-1">
          <span className="text-xs text-muted">都不能用時改用</span>
          <select
            value={draft.fallback ?? ""}
            onChange={(e) => setDraft({ ...draft, fallback: e.target.value || null })}
            className="rounded-lg border border-line bg-panel px-2 py-1.5"
            disabled={local}
            title={local ? "本地模式不設備援：敏感內容不能送上雲端" : undefined}
          >
            <option value="">{local ? "不備援（敏感內容不上雲）" : "不備援，直接失敗"}</option>
            {modes
              .filter((m) => m.id !== mode.id)
              .map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
          </select>
        </label>
      </div>
      {error && <div className="mt-2 text-sm text-danger">{error}</div>}
      <div className="mt-3 flex items-center gap-2">
        <Primary disabled={!dirty || busy} onClick={() => void run(() => api.saveMode(mode.id, draft))}>
          {busy && <Loader2 className="size-3.5 animate-spin" />}儲存
        </Primary>
        {dirty && <Button onClick={() => setDraft(saved)}>取消變更</Button>}
        {mode.customized && !dirty && (
          <Button disabled={busy} onClick={() => void run(() => api.resetMode(mode.id))}>
            還原預設
          </Button>
        )}
      </div>
    </div>
  );
}

function IconButton({ label, children, ...props }: React.ButtonHTMLAttributes<HTMLButtonElement> & { label: string }) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      {...props}
      className="rounded p-1 text-muted enabled:hover:bg-panel enabled:hover:text-fg disabled:opacity-30"
    >
      {children}
    </button>
  );
}

function Modes({ data }: { data: SettingsPayload }) {
  const label = (id: string) => data.modes.find((m) => m.id === id)?.label ?? id;
  return (
    <Section
      title="模式與備援順序"
      desc="每個模式由上往下找第一個能用的模型；改完從下一次執行開始生效。"
    >
      <div className="grid gap-3 lg:grid-cols-2">
        {data.modes.map((m) => (
          <ModeEditor key={JSON.stringify(m)} mode={m} modes={data.modes} models={data.models} />
        ))}
      </div>
      <div className="mt-4 rounded-xl bg-bg p-3 text-sm text-muted">
        <div>
          🤖 自動模式依用途選：
          {Object.entries(data.auto)
            .filter(([p]) => p !== "dev" && p !== "eval")
            .map(([p, m]) => `${PURPOSE_LABELS[p] ?? p}→${label(m)}`)
            .join("、")}
        </div>
        <div className="mt-1">🔒 判讀到敏感信件時，不管選哪個模式都改用本地模式。</div>
      </div>
    </Section>
  );
}

// ---- 上限 ----

function BudgetForm({ budget, defaults }: { budget: Budget; defaults: Budget }) {
  const qc = useQueryClient();
  const [draft, setDraft] = useState(budget);
  const [noCap, setNoCap] = useState(budget.monthly_usd === null);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const save = useMutation({
    mutationFn: () => api.saveBudget({ ...draft, monthly_usd: noCap ? null : draft.monthly_usd || defaults.monthly_usd }),
    onSuccess: (data) => {
      qc.setQueryData(["settings"], data);
      qc.invalidateQueries({ queryKey: ["usage"] });
      qc.invalidateQueries({ queryKey: ["models"] });
      setMsg({ ok: true, text: "已儲存，下一次執行開始生效" });
    },
    onError: (e) => setMsg({ ok: false, text: e.message }),
  });

  const field = (key: keyof Budget, label: string, hint: string, prefix?: string) => (
    <label className="flex flex-col gap-1 text-sm">
      <span>{label}</span>
      <span className="flex items-center gap-1 rounded-lg border border-line bg-panel px-2 focus-within:border-muted">
        {prefix && <span className="text-muted">{prefix}</span>}
        <input
          type="number"
          inputMode="decimal"
          min={0}
          step={key === "chat_max_steps" ? 1 : 0.1}
          value={String(draft[key] ?? "")}
          disabled={key === "monthly_usd" && noCap}
          onChange={(e) =>
            setDraft({ ...draft, [key]: key === "chat_max_steps" ? Number(e.target.value) : e.target.value })
          }
          className="w-full bg-transparent py-1.5 tabular-nums outline-none disabled:opacity-40"
        />
      </span>
      <span className="text-xs text-muted">
        {hint}（預設 {prefix ?? ""}
        {String(defaults[key])}）
      </span>
    </label>
  );

  return (
    <Section title="上限" desc="擋住失控的執行與費用；到上限時會停下並告訴你做到哪裡。">
      <div className="grid gap-4 sm:grid-cols-2">
        {field("chat_max_steps", "每次對話最多幾步", "一步＝模型回應一次，含呼叫工具")}
        {field("chat_max_cost_usd", "每次對話費用上限", "超過就停下回報", "US$")}
        {field("triage_daily_usd", "每天判讀費用上限", "台北時間每天重算，沒判的信留給隔天補抓", "US$")}
        <div className="flex flex-col gap-1">
          {field("monthly_usd", "每月費用上限", "超過後對話一律改用快速模式", "US$")}
          <label className="flex items-center gap-1.5 text-xs text-muted">
            <input type="checkbox" checked={noCap} onChange={(e) => setNoCap(e.target.checked)} />
            不設每月上限
          </label>
        </div>
      </div>
      <div className="mt-4 flex items-center gap-3">
        <Primary onClick={() => save.mutate()} disabled={save.isPending}>
          {save.isPending && <Loader2 className="size-3.5 animate-spin" />}儲存上限
        </Primary>
        {msg && <span className={cn("text-sm", msg.ok ? "text-ok" : "text-danger")}>{msg.text}</span>}
      </div>
    </Section>
  );
}

// ---- 用量 ----

function Usage() {
  const { data, error } = useQuery({ queryKey: ["usage"], queryFn: () => api.usage(30) });
  if (error) return <Section title="用量與費用">讀取失敗：{error.message}</Section>;
  if (!data) return <Section title="用量與費用">載入中…</Section>;
  const { month } = data;
  const spent = Number(month.spent);
  const cap = month.cap === null ? null : Number(month.cap);
  const ratio = cap ? Math.min(spent / cap, 1) : 0;
  return (
    <Section title="用量與費用" desc="依台北時間；費用是呼叫當下用標準價算的估計值，以各家帳單為準。">
      <div className="flex flex-wrap items-end gap-x-6 gap-y-2">
        <div>
          <div className="text-xs text-muted">本月（{month.start.slice(5).replace("-", "/")} 起）</div>
          <div className="text-3xl font-semibold tabular-nums">{usd(spent)}</div>
        </div>
        <div className="min-w-48 flex-1 pb-1.5">
          <div className="flex justify-between text-xs text-muted">
            <span>{cap === null ? "沒有設每月上限" : `上限 ${usd(cap)}`}</span>
            {cap !== null && <span>{Math.round((spent / cap) * 100)}%</span>}
          </div>
          {cap !== null && (
            <div className="mt-1 h-2 overflow-hidden rounded-full bg-bg" role="meter" aria-valuenow={spent} aria-valuemax={cap}>
              <div
                className={cn("h-full rounded-full", month.capped ? "bg-danger" : "bg-accent")}
                style={{ width: `${ratio * 100}%` }}
              />
            </div>
          )}
        </div>
      </div>
      {month.capped && (
        <div className="mt-3 flex items-center gap-1.5 text-sm text-danger">
          <AlertTriangle className="size-4" /> 本月已達上限，對話一律改用快速模式。
        </div>
      )}
      <div className="mt-6">
        <div className="mb-2 text-sm font-medium">最近 30 天每日費用</div>
        <DailyCostChart days={data.days} />
      </div>
      <div className="mt-6 grid gap-6 md:grid-cols-[1fr_2fr]">
        <table className="w-full text-sm">
          <caption className="mb-1 text-left text-sm font-medium">本月依用途</caption>
          <tbody>
            {Object.entries(month.by_purpose).map(([p, c]) => (
              <tr key={p} className="border-t border-line">
                <td className="py-1.5">{PURPOSE_LABELS[p] ?? p}</td>
                <td className="py-1.5 text-right tabular-nums">{usd(c, 4)}</td>
              </tr>
            ))}
            {Object.keys(month.by_purpose).length === 0 && (
              <tr>
                <td className="py-1.5 text-muted">本月還沒有用量</td>
              </tr>
            )}
          </tbody>
        </table>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <caption className="mb-1 text-left text-sm font-medium">本月依模型</caption>
            <thead className="text-xs text-muted">
              <tr>
                <th className="py-1 text-left font-normal">模型</th>
                <th className="py-1 text-right font-normal">次數</th>
                <th className="py-1 text-right font-normal">輸入 token</th>
                <th className="py-1 text-right font-normal">輸出 token</th>
                <th className="py-1 text-right font-normal">費用</th>
              </tr>
            </thead>
            <tbody className="tabular-nums">
              {month.by_model.map((m) => (
                <tr key={`${m.provider}/${m.model}`} className="border-t border-line">
                  <td className="py-1.5 pr-2">{m.model}</td>
                  <td className="py-1.5 text-right">{m.calls.toLocaleString()}</td>
                  <td className="py-1.5 text-right">{m.input.toLocaleString()}</td>
                  <td className="py-1.5 text-right">{m.output.toLocaleString()}</td>
                  <td className="py-1.5 text-right">{usd(m.cost, 4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </Section>
  );
}

// ---- 模型清單 ----

function Models({ models }: { models: SettingsModel[] }) {
  return (
    <Section title="模型清單" desc="雲端模型的價格是每百萬 token（標準價）；本機模型不用錢。">
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="text-xs text-muted">
            <tr>
              <th className="py-1 text-left font-normal">模型</th>
              <th className="py-1 text-left font-normal">供應商</th>
              <th className="py-1 text-left font-normal">狀態</th>
              <th className="py-1 text-right font-normal">上下文</th>
              <th className="py-1 text-left font-normal pl-3">能力</th>
              <th className="py-1 text-right font-normal">輸入／輸出</th>
            </tr>
          </thead>
          <tbody>
            {models.map((m) => (
              <tr key={`${m.provider}/${m.model_id}`} className="border-t border-line">
                <td className="py-1.5 pr-2">{m.label}</td>
                <td className="py-1.5 pr-2 text-muted">{m.provider}</td>
                <td className={cn("py-1.5 pr-2", m.selectable ? "text-ok" : "text-muted")}>
                  {m.selectable ? "可用" : m.note}
                </td>
                <td className="py-1.5 text-right tabular-nums">
                  {m.context_window ? `${Math.round(m.context_window / 1000).toLocaleString()}K` : "—"}
                </td>
                <td className="py-1.5 pl-3 text-muted">
                  {[m.vision && "圖片", m.thinking && "思考"].filter(Boolean).join("、") || "—"}
                </td>
                <td className="py-1.5 text-right tabular-nums">
                  {m.price ? `$${m.price.input}／$${m.price.output}` : m.provider === "ollama" ? "免費" : "—"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Section>
  );
}

export function SettingsApp() {
  const { data, error } = useQuery({ queryKey: ["settings"], queryFn: api.settings });
  return (
    <div className="h-full overflow-y-auto">
      <header className="sticky top-0 z-10 flex h-12 items-center gap-2 border-b border-line bg-bg/90 px-4 backdrop-blur">
        <Link href="/" className="flex items-center gap-1 rounded-md px-2 py-1 text-sm text-muted hover:bg-panel hover:text-fg">
          <ArrowLeft className="size-4" /> 回到對話
        </Link>
        <div className="text-sm font-medium">設定</div>
      </header>
      <main className="mx-auto w-full max-w-5xl space-y-5 px-4 py-6">
        {error && <div className="text-danger">讀取設定失敗：{error.message}</div>}
        {!data && !error && <div className="text-muted">載入中…</div>}
        {data && (
          <>
            <Providers providers={data.providers} />
            <Usage />
            <Modes data={data} />
            <BudgetForm budget={data.budget} defaults={data.budget_defaults} />
            <Models models={data.models} />
          </>
        )}
      </main>
    </div>
  );
}
