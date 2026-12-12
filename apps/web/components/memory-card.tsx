"use client";

// 對話內確認卡（P6-6c）：記憶、分類規則、修正範例顯示現況（#103），可就地編輯（#106）

import { useQuery } from "@tanstack/react-query";
import { Brain, Check, Pencil, Undo2, X } from "lucide-react";
import Link from "next/link";
import { useState, type ReactNode } from "react";
import { api, type FeedbackEntry, type MemoryCurrent } from "@/lib/api";
import type { ToolView } from "@/lib/turns";
import { Editor, FeedbackText, MemoryText, Tag, useAct, type Act } from "./memory-shared";
import { Button, Primary } from "./settings-app";

// 和 agent/core/memory.py 的 MemoryWriter.submit、modules/mail/procedural.py 的 reclassify 回傳文字一致
const REFS: Record<string, { kind: "memory" | "feedback"; pattern: RegExp }> = {
  memory_propose: { kind: "memory", pattern: /記憶 #(\d+)/ },
  rule_propose: { kind: "memory", pattern: /記憶 #(\d+)/ },
  reclassify: { kind: "feedback", pattern: /修正 #(\d+)/ },
};

export type MemoryRef = { kind: "memory" | "feedback"; id: number; duplicate: boolean; proposed: string | null };

export function memoryRef(tool: ToolView): MemoryRef | null {
  const ref = REFS[tool.name];
  if (!ref || !tool.result || tool.result.isError) return null;
  const m = tool.result.text.match(ref.pattern);
  if (!m) return null;
  const { subject, content } = tool.args ?? {};
  const proposed = typeof subject === "string" && typeof content === "string" ? `${subject}：${content}` : null;
  return { kind: ref.kind, id: Number(m[1]), duplicate: tool.result.text.startsWith("已有"), proposed };
}

const ENDED: Record<string, string> = { reject: "沒有記（已拒絕）", undo: "已撤銷", delete: "已刪除" };

function Card({ label, state, children, actions, act }: {
  label: string;
  state: ReactNode;
  children?: ReactNode;
  actions?: ReactNode;
  act?: Act;
}) {
  return (
    <div className="rounded-lg border border-line bg-panel px-3 py-2 text-sm">
      <div className="flex flex-wrap items-center gap-1.5">
        <Brain className="size-3.5 text-muted" />
        <span className="font-medium">{label}</span>
        {state}
        <Link href="/memory" className="ml-auto text-xs text-muted hover:text-fg">記憶頁</Link>
      </div>
      {children && <div className="mt-1.5">{children}</div>}
      {actions && <div className="mt-2 flex flex-wrap gap-1.5">{actions}</div>}
      {act?.error && <div className="mt-1.5 text-xs text-danger">{act.error.message}</div>}
    </div>
  );
}

function MemoryRefCard({ id, duplicate, proposed }: Omit<MemoryRef, "kind">) {
  const act = useAct();
  const [editing, setEditing] = useState(false);
  const { data, error } = useQuery<MemoryCurrent>({
    queryKey: ["memories", "current", id],
    queryFn: () => api.memoryCurrent([id]).then((d) => d[0]),
  });
  if (!data) return <Card label="記憶" state={<Tag>{error ? "讀取失敗" : "載入中…"}</Tag>} />;

  const { item, ended } = data;
  if (!item) return (
    <Card label="記憶" state={<Tag>{ENDED[ended ?? "delete"] ?? "已刪除"}</Tag>}>
      {proposed && <div className="text-muted line-through">{proposed}</div>}
    </Card>
  );

  const label = item.layer === "procedural" ? "分類規則" : "記憶";
  const edited = item.id !== id;
  const state = duplicate ? <Tag>已有，沒有新增</Tag>
    : item.status === "candidate" ? <Tag tone="accent">待確認</Tag>
    : item.status === "confirmed" ? <Tag tone="accent">已生效{edited && "（改過）"}</Tag>
    : <Tag>{item.status === "muted" ? "不要再提" : "已封存"}</Tag>;
  const actions = editing || duplicate ? null
    : item.status === "candidate" ? (
      <>
        <Primary onClick={() => act.mutate(() => api.memoryAction(item.id, "confirm"))}><Check className="size-4" /> 確認</Primary>
        <Button onClick={() => setEditing(true)}><Pencil className="size-4" /> 改</Button>
        <Button onClick={() => act.mutate(() => api.memoryAction(item.id, "reject"))}><X className="size-4" /> 不要</Button>
      </>
    ) : item.status === "confirmed" ? (
      <Button onClick={() => act.mutate(() => api.memoryAction(item.id, "undo"))}
              title={item.replaces_id ? `刪掉這版，換回 #${item.replaces_id}` : "刪掉這筆"}>
        <Undo2 className="size-4" /> 撤銷
      </Button>
    ) : null;

  return (
    <Card label={label} state={state} actions={actions} act={act}>
      <MemoryText item={item} />
      {editing && <Editor item={item} act={act} onClose={() => setEditing(false)} />}
    </Card>
  );
}

function FeedbackRefCard({ id }: { id: number }) {
  const act = useAct();
  const { data, error } = useQuery<FeedbackEntry[]>({ queryKey: ["feedback"], queryFn: api.feedback });
  if (!data) return <Card label="修正範例" state={<Tag>{error ? "讀取失敗" : "載入中…"}</Tag>} />;
  const f = data.find((x) => x.id === id);
  if (!f) return <Card label="修正範例" state={<Tag>已刪除</Tag>} />;

  const actions = f.status === "candidate" ? (
    <>
      <Primary onClick={() => act.mutate(() => api.feedbackAction(f.id, "confirm"))}><Check className="size-4" /> 確認</Primary>
      <Button onClick={() => act.mutate(() => api.feedbackAction(f.id, "reject"))}><X className="size-4" /> 不要</Button>
    </>
  ) : (
    <Button onClick={() => act.mutate(() => api.deleteFeedback(f.id))} title="不再當判讀範例；信的分類和標籤不變">
      <Undo2 className="size-4" /> 撤銷
    </Button>
  );
  return (
    <Card label="修正範例" state={<Tag tone="accent">{f.status === "candidate" ? "待確認" : "已生效"}</Tag>}
          actions={actions} act={act}>
      <FeedbackText f={f} />
    </Card>
  );
}

export function MemoryCard({ memRef }: { memRef: MemoryRef }) {
  return memRef.kind === "memory"
    ? <MemoryRefCard id={memRef.id} duplicate={memRef.duplicate} proposed={memRef.proposed} />
    : <FeedbackRefCard id={memRef.id} />;
}
