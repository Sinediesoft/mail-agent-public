"use client";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Brain, Gauge, Loader2, LogOut, Mail, MailCheck, Menu, MessageSquarePlus, Settings, Trash2 } from "lucide-react";
import Link from "next/link";
import { useEffect, useState, useSyncExternalStore } from "react";
import { api, type ConversationSummary } from "@/lib/api";
import { cn } from "@/lib/cn";
import { useApprovals } from "./approval-card";
import { ChatView } from "./chat-view";
import { ContextPanel } from "./context-panel";

// 目前的對話放在網址 #c=<id>，重新整理或另開分頁都回得來
function readHash() {
  const m = /^#c=([0-9a-f]{32})$/.exec(window.location.hash);
  return m ? m[1] : null;
}

function subscribeHash(cb: () => void) {
  window.addEventListener("hashchange", cb);
  return () => window.removeEventListener("hashchange", cb);
}

function go(id: string | null) {
  if (id) window.location.hash = `c=${id}`;
  else history.pushState(null, "", window.location.pathname);
  window.dispatchEvent(new HashChangeEvent("hashchange"));
}

function groupOf(iso: string, now: Date) {
  const d = new Date(iso);
  const day = 86_400_000;
  const start = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  if (d.getTime() >= start) return "今天";
  if (d.getTime() >= start - 6 * day) return "過去 7 天";
  return "更早";
}

/** 只在有資料時才讀現在時間（預先產生頁面時不會跑到這裡）。 */
function grouped(list: ConversationSummary[]) {
  const now = new Date();
  const groups = new Map<string, ConversationSummary[]>();
  for (const c of list) {
    const g = groupOf(c.updated_at, now);
    groups.set(g, [...(groups.get(g) ?? []), c]);
  }
  return groups;
}

function Sidebar({
  current,
  onPick,
  className,
}: {
  current: string | null;
  onPick: (id: string | null) => void;
  className?: string;
}) {
  const qc = useQueryClient();
  const { data, isLoading } = useQuery({ queryKey: ["conversations"], queryFn: api.conversations, refetchInterval: 15_000 });
  const groups = data ? grouped(data) : new Map<string, ConversationSummary[]>();

  async function remove(c: ConversationSummary) {
    if (!window.confirm(`刪除「${c.title}」？對話內容會一起刪掉，不能復原。`)) return;
    try {
      await api.remove(c.id);
    } catch (e) {
      window.alert(e instanceof Error ? e.message : String(e));
      return;
    }
    if (c.id === current) onPick(null);
    qc.invalidateQueries({ queryKey: ["conversations"] });
  }

  return (
    <aside className={cn("flex h-full w-64 shrink-0 flex-col bg-sidebar", className)}>
      <div className="flex items-center gap-2 px-4 pt-4 pb-3 font-semibold">
        <Mail className="size-5 text-accent" /> Mail Agent
      </div>
      <div className="px-2">
        <button
          onClick={() => onPick(null)}
          className="flex w-full items-center gap-2 rounded-lg px-2 py-2 text-sm hover:bg-bg"
        >
          <MessageSquarePlus className="size-4" /> 新對話
        </button>
      </div>
      <nav className="mt-2 min-h-0 flex-1 overflow-y-auto px-2 pb-4 text-sm">
        {isLoading && <div className="px-2 text-muted">載入中…</div>}
        {[...groups].map(([group, items]) => (
          <div key={group} className="mt-3">
            <div className="px-2 pb-1 text-xs text-muted">{group}</div>
            {items.map((c) => (
              <div
                key={c.id}
                className={cn(
                  "group flex items-center rounded-lg pr-1 hover:bg-bg",
                  c.id === current && "bg-bg font-medium",
                )}
              >
                <button onClick={() => onPick(c.id)} className="flex min-w-0 flex-1 items-center gap-1.5 px-2 py-1.5 text-left">
                  {c.active_run && <Loader2 className="size-3.5 shrink-0 animate-spin text-accent" />}
                  <span className="truncate">{c.title}</span>
                  {c.channel === "line" && (
                    <span className="ml-auto shrink-0 rounded bg-soft px-1 text-[11px] font-normal text-accent" title="從 LINE 開始的對話">
                      LINE
                    </span>
                  )}
                </button>
                <button
                  onClick={() => void remove(c)}
                  className="hidden rounded p-1 text-muted group-hover:block hover:text-danger"
                  aria-label={`刪除 ${c.title}`}
                  title="刪除"
                >
                  <Trash2 className="size-3.5" />
                </button>
              </div>
            ))}
          </div>
        ))}
      </nav>
      <div className="border-t border-line p-2">
        {process.env.NODE_ENV === "production" && (
          <button onClick={async () => {
            await fetch("/api/auth/logout", { method: "POST" });
            window.location.replace("/login");
          }} className="flex w-full items-center gap-2 rounded-lg px-2 py-2 text-sm text-muted hover:bg-bg hover:text-fg">
            <LogOut className="size-4" /> 登出
          </button>
        )}
        <Link href="/approvals" className="flex items-center gap-2 rounded-lg px-2 py-2 text-sm text-muted hover:bg-bg hover:text-fg">
          <MailCheck className="size-4" /> 待核准
          <ApprovalCount />
        </Link>
        <Link href="/mail" className="flex items-center gap-2 rounded-lg px-2 py-2 text-sm text-muted hover:bg-bg hover:text-fg">
          <Mail className="size-4" /> 待手動處理
          <PausedCount />
        </Link>
        <Link href="/memory" className="flex items-center gap-2 rounded-lg px-2 py-2 text-sm text-muted hover:bg-bg hover:text-fg">
          <Brain className="size-4" /> 記憶
          <PendingCount />
        </Link>
        <Link href="/settings" className="flex items-center gap-2 rounded-lg px-2 py-2 text-sm text-muted hover:bg-bg hover:text-fg">
          <Settings className="size-4" /> 設定
        </Link>
      </div>
    </aside>
  );
}

/** 待確認數（#107）：記憶、規則、修正範例合計；執行結束、按了確認類動作、切回分頁、換頁時重抓。 */
function PendingCount() {
  const opts = { refetchOnWindowFocus: true } as const;
  const memories = useQuery({ queryKey: ["memories"], queryFn: api.memories, ...opts });
  const feedback = useQuery({ queryKey: ["feedback"], queryFn: api.feedback, ...opts });
  const count = (memories.data ?? []).filter((m) => m.status === "candidate").length
    + (feedback.data ?? []).filter((f) => f.status === "candidate").length;
  if (count === 0) return null;
  return (
    <span className="ml-auto rounded-full bg-soft px-1.5 text-xs text-accent tabular-nums" title={`${count} 筆待確認`}>
      {count}
    </span>
  );
}

function ApprovalCount() {
  const count = (useApprovals().data ?? []).filter((a) => a.status === "pending").length;
  if (count === 0) return null;
  return (
    <span className="ml-auto rounded-full bg-soft px-1.5 text-xs text-accent tabular-nums" title={`${count} 封等你核准`}>
      {count}
    </span>
  );
}

function PausedCount() {
  const { data } = useQuery({ queryKey: ["paused-mail"], queryFn: api.pausedMail, refetchInterval: 30_000 });
  if (!data?.length) return null;
  return <span className="ml-auto rounded-full bg-soft px-1.5 text-xs text-accent tabular-nums">{data.length}</span>;
}

export function ChatApp() {
  const current = useSyncExternalStore(subscribeHash, readHash, () => null);
  const [mobileNav, setMobileNav] = useState(false);
  const [showContext, setShowContext] = useState(false);
  const { data: models } = useQuery({ queryKey: ["models"], queryFn: api.models, staleTime: 60_000 });
  const title = useQuery({ queryKey: ["conversations"], queryFn: api.conversations }).data?.find((c) => c.id === current)?.title;

  useEffect(() => {
    document.title = title ? `${title} · Mail Agent` : "Mail Agent";
  }, [title]);

  const pick = (id: string | null) => {
    setMobileNav(false);
    go(id);
  };

  return (
    <div className="flex h-full">
      <Sidebar current={current} onPick={pick} className="hidden md:flex" />
      {mobileNav && (
        <div className="fixed inset-0 z-30 flex md:hidden">
          <Sidebar current={current} onPick={pick} className="flex shadow-xl" />
          <button className="flex-1 bg-black/30" aria-label="關閉選單" onClick={() => setMobileNav(false)} />
        </div>
      )}
      <main className="flex min-w-0 flex-1 flex-col bg-bg">
        <header className="flex h-12 shrink-0 items-center gap-2 border-b border-line px-4">
          <button className="md:hidden" onClick={() => setMobileNav(true)} aria-label="打開選單">
            <Menu className="size-5" />
          </button>
          <div className="truncate text-sm font-medium">{title ?? "新對話"}</div>
          <button
            onClick={() => setShowContext((v) => !v)}
            className={cn(
              "ml-auto flex shrink-0 items-center gap-1 whitespace-nowrap rounded-lg px-2 py-1 text-xs text-muted hover:bg-soft hover:text-fg",
              showContext && "bg-soft text-fg",
            )}
            aria-pressed={showContext}
            title="上下文用量、清除與壓縮紀錄"
          >
            <Gauge className="size-4" /> 上下文
          </button>
        </header>
        <div className="min-h-0 flex-1">
          <ChatView key={current ?? "new"} conversationId={current} models={models} onCreate={(id) => go(id)} />
        </div>
      </main>
      {showContext && (
        <>
          <div className="hidden lg:flex">
            <ContextPanel conversationId={current} onClose={() => setShowContext(false)} />
          </div>
          <div className="fixed inset-0 z-30 flex lg:hidden">
            <button className="flex-1 bg-black/30" aria-label="關閉上下文面板" onClick={() => setShowContext(false)} />
            <div className="flex max-w-[85vw] shadow-xl">
              <ContextPanel conversationId={current} onClose={() => setShowContext(false)} />
            </div>
          </div>
        </>
      )}
    </div>
  );
}
