"use client";

import { useQuery } from "@tanstack/react-query";
import { ArrowLeft, Check, EyeOff, Pencil, RotateCcw, Trash2, Undo2, X } from "lucide-react";
import Link from "next/link";
import { useState, type ReactNode } from "react";
import { api, type EpisodeEntry, type FeedbackEntry, type MemoryEntry } from "@/lib/api";
import { cn } from "@/lib/cn";
import { A, chatLink, day, Editor, FeedbackText, MemoryText, Tag, useAct, type Act } from "./memory-shared";
import { Button, Primary, Section } from "./settings-app";

const TABS = [
  { id: "semantic", label: "語意" },
  { id: "procedural", label: "規則" },
  { id: "feedback", label: "範例" },
  { id: "episodes", label: "情節" },
] as const;
type Tab = (typeof TABS)[number]["id"];

function Source({ item }: { item: MemoryEntry }) {
  const [kind, id] = item.source_ref?.split(":") ?? [];
  const who = item.source_type === "user" ? "你說的" : "助理提的";
  if (kind === "conversation" && id) return <Meta>{who}・<A href={chatLink(id)}>來源對話</A></Meta>;
  if (kind === "episode" && id) return <Meta>整理對話時提的・<A href={chatLink(id)}>原本的對話</A></Meta>;
  return <Meta>{who}</Meta>;
}

function Meta({ children }: { children: ReactNode }) {
  return <span>{children}</span>;
}

function Row({ children, actions, muted }: { children: ReactNode; actions: ReactNode; muted?: boolean }) {
  return (
    <div className={cn("flex flex-col gap-2 border-t border-line py-3 first:border-t-0 sm:flex-row sm:items-start",
      muted && "opacity-60")}>
      <div className="min-w-0 flex-1 text-sm">{children}</div>
      <div className="flex shrink-0 flex-wrap gap-1.5">{actions}</div>
    </div>
  );
}

function sure(what: string) {
  return window.confirm(`刪除${what}？刪除後無法復原。`);
}

// ---- 待確認（#101：記憶、規則、範例混在一起，新的在前） ----

function Pending({ memories, feedback, act }: { memories: MemoryEntry[]; feedback: FeedbackEntry[]; act: Act }) {
  const [editing, setEditing] = useState<number | null>(null);
  const byId = new Map(memories.map((m) => [m.id, m]));
  const items = [
    ...memories.filter((m) => m.status === "candidate").map((m) => ({ at: m.created_at, m })),
    ...feedback.filter((f) => f.status === "candidate").map((f) => ({ at: f.created_at, f })),
  ].sort((a, b) => b.at.localeCompare(a.at));

  return (
    <Section title={`待確認（${items.length}）`}
             desc="助理提的、或對話讀過信件後記下的，確認後才會用到。">
      {items.length === 0 && <div className="text-sm text-muted">沒有待確認的項目。</div>}
      {items.map((x) => "m" in x && x.m ? (
        <Row key={`m${x.m.id}`} actions={editing === x.m.id ? null : (
          <>
            <Primary onClick={() => act.mutate(() => api.memoryAction(x.m.id, "confirm"))}><Check className="size-4" /> 確認</Primary>
            <Button onClick={() => setEditing(x.m.id)}><Pencil className="size-4" /> 改</Button>
            <Button onClick={() => act.mutate(() => api.memoryAction(x.m.id, "reject"))}><X className="size-4" /> 不要</Button>
          </>
        )}>
          <div className="mb-1 flex gap-1.5"><Tag tone="accent">{x.m.layer === "procedural" ? "分類規則" : "記憶"}</Tag></div>
          <MemoryText item={x.m} older={x.m.replaces_id ? byId.get(x.m.replaces_id) : undefined} />
          <div className="mt-1 text-xs text-muted"><Source item={x.m} />・{day(x.m.created_at)}</div>
          {editing === x.m.id && <Editor item={x.m} act={act} onClose={() => setEditing(null)} />}
        </Row>
      ) : "f" in x && x.f ? (
        <Row key={`f${x.f.id}`} actions={(
          <>
            <Primary onClick={() => act.mutate(() => api.feedbackAction(x.f.id, "confirm"))}><Check className="size-4" /> 確認</Primary>
            <Button onClick={() => act.mutate(() => api.feedbackAction(x.f.id, "reject"))}><X className="size-4" /> 不要</Button>
          </>
        )}>
          <div className="mb-1 flex gap-1.5"><Tag tone="accent">修正範例</Tag></div>
          <FeedbackText f={x.f} />
        </Row>
      ) : null)}
    </Section>
  );
}

// ---- 分頁 ----

function MemoryList({ items, act, empty }: { items: MemoryEntry[]; act: Act; empty: string }) {
  const [editing, setEditing] = useState<number | null>(null);
  if (items.length === 0) return <div className="text-sm text-muted">{empty}</div>;
  return items.map((m) => {
    const muted = m.status === "muted";
    return (
      <Row key={m.id} muted={muted && editing !== m.id} actions={editing === m.id ? null : (
        <>
          {!muted && <Button onClick={() => setEditing(m.id)}><Pencil className="size-4" /> 編輯</Button>}
          {!muted && m.replaces_id && (
            <Button onClick={() => act.mutate(() => api.memoryAction(m.id, "undo"))} title={`刪掉這版，換回 #${m.replaces_id}`}>
              <Undo2 className="size-4" /> 還原上一版
            </Button>
          )}
          <Button onClick={() => act.mutate(() => api.memoryAction(m.id, muted ? "unmute" : "mute"))}>
            {muted ? <><RotateCcw className="size-4" /> 恢復</> : <><EyeOff className="size-4" /> 不要再提</>}
          </Button>
          <Button className="text-danger" onClick={() => sure("這筆" + (m.layer === "procedural" ? "規則" : "記憶") + "和它的舊版本") && act.mutate(() => api.deleteMemory(m.id))}>
            <Trash2 className="size-4" /> 刪除
          </Button>
        </>
      )}>
        <MemoryText item={m} />
        <div className="mt-1 flex flex-wrap items-center gap-x-1 text-xs text-muted">
          {muted && <Tag>不要再提</Tag>}
          <Source item={m} />
          <span>・用過 {m.use_count} 次</span>
          {m.last_used_at && <span>・上次 {day(m.last_used_at)}</span>}
          <span>・更新 {day(m.updated_at)}</span>
        </div>
        {editing === m.id && <Editor item={m} act={act} onClose={() => setEditing(null)} />}
      </Row>
    );
  });
}

function FeedbackList({ items, act }: { items: FeedbackEntry[]; act: Act }) {
  if (items.length === 0) return <div className="text-sm text-muted">還沒有修正範例。在 Gmail 改 AI 標籤、或在對話裡請助理改分類，就會記在這裡。</div>;
  return items.map((f) => (
    <Row key={f.id} actions={(
      <Button className="text-danger" onClick={() => sure("這筆範例") && act.mutate(() => api.deleteFeedback(f.id))}>
        <Trash2 className="size-4" /> 刪除
      </Button>
    )}>
      <FeedbackText f={f} />
    </Row>
  ));
}

function EpisodeList({ items, act }: { items: EpisodeEntry[]; act: Act }) {
  if (items.length === 0) return <div className="text-sm text-muted">還沒有情節。對話閒置 30 分鐘後，助理會把它整理成一段摘要。</div>;
  return items.map((e) => (
    <Row key={e.id} muted={e.muted} actions={(
      <>
        <Button onClick={() => act.mutate(() => api.episodeAction(e.id, e.muted ? "unmute" : "mute"))}>
          {e.muted ? <><RotateCcw className="size-4" /> 恢復</> : <><EyeOff className="size-4" /> 不要再提</>}
        </Button>
        <Button className="text-danger" onClick={() => sure("這段情節") && act.mutate(() => api.deleteEpisode(e.id))}>
          <Trash2 className="size-4" /> 刪除
        </Button>
      </>
    )}>
      <div>{e.summary}</div>
      {e.entities.length > 0 && (
        <div className="mt-1 flex flex-wrap gap-1">{e.entities.map((x) => <Tag key={x}>{x}</Tag>)}</div>
      )}
      <div className="mt-1 flex flex-wrap items-center gap-x-1 text-xs text-muted">
        {e.muted && <Tag>不要再提</Tag>}
        {e.tainted && <Tag tone="danger">讀過信件內容</Tag>}
        <span>{day(e.occurred_at)}</span>
        {e.conversation_id ? <>・<A href={chatLink(e.conversation_id)}>原本的對話</A></> : <span>・對話已刪</span>}
        <span>・用過 {e.use_count} 次</span>
        <span>・{e.model}</span>
      </div>
    </Row>
  ));
}

export function MemoryApp() {
  const [tab, setTab] = useState<Tab>("semantic");
  const act = useAct();
  const memories = useQuery({ queryKey: ["memories"], queryFn: api.memories });
  const feedback = useQuery({ queryKey: ["feedback"], queryFn: api.feedback });
  const episodes = useQuery({ queryKey: ["episodes"], queryFn: api.episodes });
  const error = memories.error ?? feedback.error ?? episodes.error;
  const live = (layer: MemoryEntry["layer"]) => (memories.data ?? []).filter((m) => m.layer === layer && m.status !== "candidate");
  const lists = {
    semantic: live("semantic"),
    procedural: live("procedural"),
    feedback: (feedback.data ?? []).filter((f) => f.status === "confirmed"),
    episodes: episodes.data ?? [],
  };

  return (
    <div className="h-full overflow-y-auto">
      <header className="sticky top-0 z-10 flex h-12 items-center gap-2 border-b border-line bg-bg/90 px-4 backdrop-blur">
        <Link href="/" className="flex items-center gap-1 rounded-md px-2 py-1 text-sm text-muted hover:bg-panel hover:text-fg">
          <ArrowLeft className="size-4" /> 回到對話
        </Link>
        <div className="text-sm font-medium">記憶</div>
      </header>
      <main className="mx-auto w-full max-w-4xl space-y-5 px-4 py-6">
        {error && <div className="text-danger">讀取失敗：{error.message}</div>}
        {act.error && (
          <div className="flex items-center gap-2 rounded-lg border border-danger/40 px-3 py-2 text-sm text-danger">
            <span className="flex-1">{act.error.message}</span>
            <button onClick={() => act.reset()} aria-label="關閉"><X className="size-4" /></button>
          </div>
        )}
        {!memories.data || !feedback.data || !episodes.data ? (
          !error && <div className="text-muted">載入中…</div>
        ) : (
          <>
            <Pending memories={memories.data} feedback={feedback.data} act={act} />
            <section className="rounded-2xl border border-line bg-panel p-5">
              <div role="tablist" className="mb-3 flex gap-1 border-b border-line">
                {TABS.map((t) => (
                  <button key={t.id} role="tab" aria-selected={tab === t.id} onClick={() => setTab(t.id)}
                          className={cn("-mb-px border-b-2 px-3 py-2 text-sm",
                            tab === t.id ? "border-accent font-medium" : "border-transparent text-muted hover:text-fg")}>
                    {t.label} <span className="text-xs text-muted">{lists[t.id].length}</span>
                  </button>
                ))}
              </div>
              {tab === "semantic" && <MemoryList items={lists.semantic} act={act} empty="還沒有記憶。在對話裡說「記住…」就會記在這裡。" />}
              {tab === "procedural" && <MemoryList items={lists.procedural} act={act} empty="還沒有分類規則。在對話裡說「以後 OO 寄的信都歸到…」就會記在這裡。" />}
              {tab === "feedback" && <FeedbackList items={lists.feedback} act={act} />}
              {tab === "episodes" && <EpisodeList items={lists.episodes} act={act} />}
            </section>
          </>
        )}
      </main>
    </div>
  );
}
