"use client";

import { useQuery } from "@tanstack/react-query";
import { ChevronRight, Scissors, Shrink, X } from "lucide-react";
import Link from "next/link";
import { useState } from "react";
import {
  api,
  type ApprovalInfo,
  type ApprovalStatus,
  type ContextEditInfo,
  type ContextStep,
  type MemoryUseInfo,
  type WorkNote,
} from "@/lib/api";

// 上下文檢視器（P5-5，決策 #57）：目前用量、每步變化、清除與壓縮紀錄

const CLEAR_AT = 0.7; // 與 agent/core/context.py 的 CLEAR_AT 相同

// 七個粗估區塊併成三類（類別色只有前 4 格，見 globals.css）；顏色跟著類別固定
const GROUPS = [
  { key: "fixed", label: "系統提示與工具", parts: ["system", "tools"], color: "var(--series-1)" },
  { key: "chat", label: "對話", parts: ["user", "assistant", "thinking", "tool_calls"], color: "var(--series-2)" },
  { key: "results", label: "工具結果", parts: ["tool_results"], color: "var(--series-3)" },
] as const;

const PART_LABELS: Record<string, string> = {
  system: "系統提示",
  tools: "工具定義",
  user: "使用者（含摘要）",
  assistant: "模型回覆",
  thinking: "思考",
  tool_calls: "工具呼叫",
  tool_results: "工具結果",
};

const n = (v: number) => Math.round(v).toLocaleString("en-US");
const pct = (v: number, of: number) => `${Math.round((v / of) * 100)}%`;

type Point = ContextStep & { x: number; round: number };

function points(steps: ContextStep[]): Point[] {
  const rounds = new Map<string, number>();
  return steps.map((s, x) => {
    if (!rounds.has(s.run_id)) rounds.set(s.run_id, rounds.size + 1);
    return { ...s, x, round: rounds.get(s.run_id)! };
  });
}

/** 粗估各區塊按比例放大到實際 token，讓加總等於供應商回報的值。 */
function scaledParts(p: ContextStep) {
  const rough = Object.values(p.parts).reduce((a, b) => a + b, 0) || 1;
  return Object.fromEntries(Object.entries(p.parts).map(([k, v]) => [k, (v / rough) * p.actual]));
}

function Usage({ last }: { last: Point }) {
  const parts = scaledParts(last);
  const groups = GROUPS.map((g) => ({ ...g, value: g.parts.reduce((a, k) => a + (parts[k] ?? 0), 0) }));
  const whole = last.limit ?? last.actual;
  return (
    <section>
      <h3 className="text-xs font-medium text-muted">目前用量（第 {last.round} 輪第 {last.step} 步）</h3>
      <div className="mt-1 text-lg font-semibold">
        {n(last.actual)}
        <span className="text-sm font-normal text-muted">
          {last.limit ? ` / ${n(last.limit)} token（${pct(last.actual, last.limit)}）` : " token（沒有上限）"}
        </span>
      </div>
      <div
        className="relative mt-2 flex h-2 gap-[2px] overflow-hidden rounded-full bg-line"
        role="img"
        aria-label={groups.map((g) => `${g.label} ${n(g.value)}`).join("、")}
      >
        {groups
          .filter((g) => g.value > 0)
          .map((g) => (
            <div
              key={g.key}
              title={`${g.label}：${n(g.value)} token`}
              style={{ width: `${(g.value / whole) * 100}%`, background: g.color }}
            />
          ))}
        {last.limit && (
          <div className="absolute inset-y-0 w-px bg-fg/60" style={{ left: `${CLEAR_AT * 100}%` }} title="70%：開始壓縮" />
        )}
      </div>
      {last.limit && <div className="mt-1 text-[11px] text-muted">直線＝70%，超過就先摘要壓縮</div>}
      <ul className="mt-2 space-y-1 text-xs">
        {groups.map((g) => (
          <li key={g.key} className="flex items-center gap-1.5">
            <span className="inline-block size-2.5 rounded-sm" style={{ background: g.color }} />
            <span className="text-muted">{g.label}</span>
            <span className="ml-auto tabular-nums">{n(g.value)}</span>
          </li>
        ))}
      </ul>
      <details className="mt-2 text-xs">
        <summary className="cursor-pointer text-muted">各區塊明細</summary>
        <table className="mt-1 w-full">
          <tbody>
            {Object.entries(PART_LABELS).map(([k, label]) => (
              <tr key={k}>
                <td className="py-0.5 text-muted">{label}</td>
                <td className="py-0.5 text-right tabular-nums">{n(parts[k] ?? 0)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <div className="mt-1 text-muted">各區塊依字數粗估，再按比例對到實際總數</div>
      </details>
    </section>
  );
}

const W = 280;
const H = 120;

function StepChart({ pts, edits }: { pts: Point[]; edits: Map<string, ContextEditInfo[]> }) {
  const [hover, setHover] = useState<number | null>(null);
  const top = Math.max(...pts.map((p) => Math.max(p.actual, p.estimated, p.limit ?? 0))) * 1.05;
  const x = (i: number) => (pts.length === 1 ? W / 2 : (i / (pts.length - 1)) * W);
  const y = (v: number) => H - (v / top) * H;
  const line = (f: (p: Point) => number | null) =>
    pts
      .map((p, i) => [p, i] as const)
      .filter(([p]) => f(p) !== null)
      .map(([p, i], j) => `${j ? "L" : "M"}${x(i).toFixed(1)},${y(f(p)!).toFixed(1)}`)
      .join("");
  const h = hover !== null ? pts[hover] : null;
  const last = pts[pts.length - 1];
  const hEdits = h ? (edits.get(`${h.run_id}:${h.step}`) ?? []) : [];

  return (
    <section>
      <h3 className="text-xs font-medium text-muted">每一步送出的大小</h3>
      <div className="mt-2 flex gap-3 text-[11px] text-muted" aria-label="圖例">
        <span className="flex items-center gap-1">
          <span className="inline-block h-0.5 w-3" style={{ background: "var(--series-1)" }} /> 實際
        </span>
        <span className="flex items-center gap-1">
          <span className="inline-block h-0.5 w-3" style={{ background: "var(--series-2)" }} /> 估計
        </span>
      </div>
      <div className="relative mt-1">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="w-full overflow-visible"
          role="img"
          aria-label={`共 ${pts.length} 步，最大 ${n(Math.max(...pts.map((p) => p.actual)))} token`}
          onMouseLeave={() => setHover(null)}
          onMouseMove={(e) => {
            const r = e.currentTarget.getBoundingClientRect();
            const i = Math.round(((e.clientX - r.left) / r.width) * (pts.length - 1));
            setHover(Math.max(0, Math.min(pts.length - 1, i)));
          }}
        >
          <line x1={0} x2={W} y1={H} y2={H} stroke="var(--line)" strokeWidth={1} />
          <path d={line((p) => p.limit)} fill="none" stroke="var(--muted)" strokeWidth={1} />
          <path d={line((p) => (p.limit ? p.limit * CLEAR_AT : null))} fill="none" stroke="var(--muted)" strokeOpacity={0.5} strokeWidth={1} />
          {last.limit && (
            <g fill="var(--muted)" fontSize={9} textAnchor="end">
              <text x={W} y={y(last.limit) - 3}>上限 {n(last.limit)}</text>
              <text x={W} y={y(last.limit * CLEAR_AT) - 3}>70%</text>
            </g>
          )}
          <path d={line((p) => p.estimated)} fill="none" stroke="var(--series-2)" strokeWidth={2} strokeLinejoin="round" />
          <path d={line((p) => p.actual)} fill="none" stroke="var(--series-1)" strokeWidth={2} strokeLinejoin="round" />
          {pts.map((p, i) =>
            edits.has(`${p.run_id}:${p.step}`) ? (
              <circle key={i} cx={x(i)} cy={H} r={4} fill="var(--fg)" stroke="var(--panel)" strokeWidth={2} />
            ) : null,
          )}
          {h && hover !== null && (
            <>
              <line x1={x(hover)} x2={x(hover)} y1={0} y2={H} stroke="var(--muted)" strokeWidth={1} />
              <circle cx={x(hover)} cy={y(h.actual)} r={4} fill="var(--series-1)" stroke="var(--panel)" strokeWidth={2} />
            </>
          )}
        </svg>
        {h && hover !== null && (
          <div
            className="pointer-events-none absolute top-0 z-10 w-48 -translate-y-full rounded-lg border border-line bg-panel p-2 text-xs shadow-md"
            style={{ left: `clamp(0px, calc(${(x(hover) / W) * 100}% - 96px), calc(100% - 192px))` }}
          >
            <div className="font-medium">第 {h.round} 輪第 {h.step} 步</div>
            <div className="mb-1 truncate text-muted">{h.model}</div>
            <Row color="var(--series-1)" label="實際" value={n(h.actual)} />
            <Row color="var(--series-2)" label="估計" value={`${n(h.estimated)}（${h.estimated >= h.actual ? "+" : ""}${pct(h.estimated - h.actual, h.actual)}）`} />
            {h.limit && <Row color="var(--muted)" label="上限" value={n(h.limit)} />}
            {hEdits.map((e) => (
              <div key={e.id} className="mt-1 text-muted">
                送出前{e.kind === "compact" ? "壓縮" : "清除"}：{n(e.before)} → {n(e.after)}
              </div>
            ))}
          </div>
        )}
      </div>
      <div className="mt-1 flex justify-between text-[11px] text-muted tabular-nums">
        <span>第 1 步</span>
        <span>● 送出前有清除或壓縮</span>
        <span>第 {pts.length} 步</span>
      </div>
    </section>
  );
}

function Row({ color, label, value }: { color: string; label: string; value: string }) {
  return (
    <div className="flex items-center gap-1.5 text-muted">
      <span className="inline-block h-0.5 w-2.5" style={{ background: color }} />
      <span>{label}</span>
      <span className="ml-auto font-medium tabular-nums text-fg">{value}</span>
    </div>
  );
}

function callText(c: ContextEditInfo["cleared"][number]) {
  const args = Object.values(c.arguments).map((v) => (typeof v === "string" ? v : JSON.stringify(v)));
  return `${c.name}(${args.join(", ")})`;
}

function Edits({ edits, rounds }: { edits: ContextEditInfo[]; rounds: Map<string, number> }) {
  return (
    <section>
      <h3 className="text-xs font-medium text-muted">清除與壓縮（{edits.length}）</h3>
      {edits.length === 0 && <div className="mt-1 text-xs text-muted">還沒有。超過上限 70% 才會發生。</div>}
      <ol className="mt-2 space-y-2">
        {[...edits].reverse().map((e) => (
          <li key={e.id} className="rounded-lg border border-line p-2 text-xs">
            <div className="flex items-center gap-1.5 font-medium">
              {e.kind === "compact" ? <Shrink className="size-3.5" /> : <Scissors className="size-3.5" />}
              {e.kind === "compact" ? "摘要壓縮" : `清除 ${e.cleared.length} 個工具結果`}
              <span className="ml-auto font-normal text-muted">
                第 {rounds.get(e.run_id) ?? "?"} 輪第 {e.step} 步前
              </span>
            </div>
            <div className="mt-1 text-muted tabular-nums">
              {n(e.before)} → {n(e.after)} token（少 {pct(e.before - e.after, e.before)}）
            </div>
            {e.kind === "compact" && e.summary && (
              <details className="mt-1">
                <summary className="cursor-pointer text-muted">看摘要</summary>
                <div className="mt-1 max-h-64 overflow-y-auto rounded bg-code p-2 whitespace-pre-wrap">{e.summary}</div>
              </details>
            )}
            {e.kind === "clear" && e.cleared.length > 0 && (
              <details className="mt-1">
                <summary className="cursor-pointer text-muted">清掉哪些</summary>
                <ul className="mt-1 max-h-48 space-y-0.5 overflow-y-auto font-mono text-[11px]">
                  {e.cleared.map((c, i) => (
                    <li key={i} className="truncate" title={callText(c)}>
                      {callText(c)}
                    </li>
                  ))}
                </ul>
              </details>
            )}
          </li>
        ))}
      </ol>
    </section>
  );
}

const REASONS: Record<string, string> = {
  vector: "這輪的話",
  email: "email 相符",
  subject: "主旨相符",
  sender: "寄件人",
  entity: "人名或 email 命中",
  search: "查詢工具",
};

function why(u: MemoryUseInfo) {
  const reason = REASONS[u.reason] ?? u.reason;
  if (u.step > 0) return `讀信第 ${u.step} 步・${reason}`;
  return u.similarity != null && u.reason !== "sender" ? `${reason} ${u.similarity.toFixed(2)}` : reason;
}

function UseRow({ u }: { u: MemoryUseInfo }) {
  const state = u.content == null ? "已刪除" : u.status === "muted" ? "不要再提" : u.status === "archived" ? "已封存" : null;
  return (
    <li className={state ? "opacity-60" : undefined}>
      <div>
        <Link href="/memory" className="font-mono text-[11px] text-muted hover:text-fg">
          {u.episode_id != null ? `情節#${u.episode_id}` : `#${u.memory_id}`}
        </Link>{" "}
        {u.content == null ? null : u.episode_id != null ? u.content : <><span className="font-medium">{u.subject}</span>：{u.content}</>}
        {state && <span className="ml-1 text-danger">{state}</span>}
      </div>
      <div className="text-muted">{why(u)}</div>
    </li>
  );
}

/** 帶入的記憶（#104、#105）：依輪分組，最新一輪在上、預設展開。 */
function Memories({ uses, rounds }: { uses: MemoryUseInfo[]; rounds: Map<string, number> }) {
  const byRun = new Map<string, MemoryUseInfo[]>();
  for (const u of uses) byRun.set(u.run_id, [...(byRun.get(u.run_id) ?? []), u]);
  const groups = [...byRun].sort(([a], [b]) => (rounds.get(b) ?? 0) - (rounds.get(a) ?? 0));
  return (
    <section>
      <h3 className="text-xs font-medium text-muted">使用的記憶（{uses.length}）</h3>
      {groups.length === 0 && <div className="mt-1 text-xs text-muted">還沒有。對話內容和記憶相關時，系統會自動帶入。</div>}
      <div className="mt-2 space-y-2">
        {groups.map(([run, items], i) => (
          <details key={run} open={i === 0} className="group rounded-lg border border-line p-2 text-xs">
            <summary className="flex cursor-pointer list-none items-center gap-1 font-medium select-none">
              <ChevronRight className="size-3.5 text-muted transition group-open:rotate-90" />
              第 {rounds.get(run) ?? "?"} 輪 · {items.length} 筆
            </summary>
            <ul className="mt-1.5 space-y-1.5">
              {items.map((u, j) => <UseRow key={j} u={u} />)}
            </ul>
          </details>
        ))}
      </div>
    </section>
  );
}

const APPROVAL_LABEL: Record<ApprovalStatus, string> = {
  pending: "等核准",
  approved: "已核准，寄出中",
  sent: "已寄出",
  rejected: "已拒絕",
  expired: "已過期",
  superseded: "已取代",
  failed: "寄出失敗",
};

function Approvals({ items }: { items: ApprovalInfo[] }) {
  if (items.length === 0) return null;
  return (
    <section>
      <h3 className="text-xs font-medium text-muted">送審（{items.length}）</h3>
      <div className="mt-1 text-xs text-muted">每輪開頭會把還沒結案、或上一輪之後有變化的送審附給模型。</div>
      <ul className="mt-2 space-y-1.5 text-xs">
        {[...items].reverse().map((a) => (
          <li key={a.id} title={new Date(a.created_at).toLocaleString("zh-TW")}>
            <span className="font-mono text-[11px] text-muted">#{a.id}</span>{" "}
            <span className={a.status === "pending" ? "text-accent" : a.status === "failed" ? "text-danger" : "text-muted"}>
              {APPROVAL_LABEL[a.status]}
              {a.status === "superseded" && a.superseded_by ? `（→ #${a.superseded_by}）` : ""}
            </span>
            <div className="whitespace-pre-wrap">{a.summary}</div>
          </li>
        ))}
      </ul>
    </section>
  );
}

function Notes({ notes }: { notes: WorkNote[] }) {
  return (
    <section>
      <h3 className="text-xs font-medium text-muted">工作筆記（{notes.length}）</h3>
      {notes.length === 0 ? (
        <div className="mt-1 text-xs text-muted">還沒有。長任務時模型會把進度記在這裡，壓縮時完整保留。</div>
      ) : (
        <ul className="mt-2 max-h-72 space-y-1.5 overflow-y-auto text-xs">
          {[...notes].reverse().map((x) => (
            <li key={x.key} title={new Date(x.updated_at).toLocaleString("zh-TW")}>
              <span className="font-mono text-[11px] text-muted">{x.key}</span>
              <div className="whitespace-pre-wrap">{x.note}</div>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

export function ContextPanel({ conversationId, onClose }: { conversationId: string | null; onClose: () => void }) {
  const { data, error } = useQuery({
    queryKey: ["context", conversationId],
    queryFn: () => api.context(conversationId!),
    enabled: !!conversationId,
  });
  const pts = data ? points(data.steps) : [];
  const rounds = new Map(pts.map((p) => [p.run_id, p.round]));
  const edits = new Map<string, ContextEditInfo[]>();
  for (const e of data?.edits ?? []) edits.set(`${e.run_id}:${e.step}`, [...(edits.get(`${e.run_id}:${e.step}`) ?? []), e]);

  return (
    <aside className="flex h-full w-80 shrink-0 flex-col border-l border-line bg-panel">
      <div className="flex h-12 shrink-0 items-center justify-between border-b border-line px-4 text-sm font-medium">
        上下文
        <button onClick={onClose} className="rounded p-1 text-muted hover:text-fg" aria-label="關閉上下文面板">
          <X className="size-4" />
        </button>
      </div>
      <div className="min-h-0 flex-1 space-y-6 overflow-y-auto p-4">
        {error && <div className="text-sm text-danger">讀取失敗：{(error as Error).message}</div>}
        {!conversationId || (data && pts.length === 0) ? (
          <div className="text-sm text-muted">還沒有紀錄。送出訊息後，這裡會顯示每一步送給模型的大小。</div>
        ) : (
          pts.length > 0 && (
            <>
              <Usage last={pts[pts.length - 1]} />
              <StepChart pts={pts} edits={edits} />
              <Approvals items={data!.approvals ?? []} />
              <Memories uses={data!.memories ?? []} rounds={rounds} />
              <Edits edits={data!.edits} rounds={rounds} />
              <Notes notes={data!.notes ?? []} />
            </>
          )
        )}
      </div>
    </aside>
  );
}
