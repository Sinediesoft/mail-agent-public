"use client";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, ExternalLink } from "lucide-react";
import Link from "next/link";
import { useState } from "react";
import { api } from "@/lib/api";

export function PausedMailApp() {
  const client = useQueryClient();
  const { data, error, isLoading } = useQuery({ queryKey: ["paused-mail"], queryFn: api.pausedMail });
  const [busy, setBusy] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  async function complete(id: string) {
    setBusy(id);
    setActionError(null);
    try {
      await api.completePausedMail(id);
      await client.invalidateQueries({ queryKey: ["paused-mail"] });
    } catch (reason) {
      setActionError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy(null);
    }
  }

  return (
    <main className="mx-auto max-w-3xl px-4 py-8">
      <Link href="/" className="inline-flex items-center gap-1 text-sm text-muted hover:text-fg"><ArrowLeft className="size-4" /> 返回對話</Link>
      <h1 className="mt-6 text-2xl font-semibold">待手動處理</h1>
      <p className="mt-2 text-sm text-muted">這些郵件含敏感內容，AI 已暫停處理。請在 Gmail 手動處理，完成後再標記。</p>
      {isLoading && <p className="mt-6 text-sm text-muted">載入中…</p>}
      {error && <p role="alert" className="mt-6 text-sm text-danger">{String(error)}</p>}
      {actionError && <p role="alert" className="mt-6 text-sm text-danger">{actionError}</p>}
      {data?.length === 0 && <p className="mt-6 text-sm text-muted">目前沒有待處理郵件。</p>}
      <ul className="mt-6 divide-y divide-line">
        {data?.map((item) => (
          <li key={item.message_id} className="flex flex-wrap items-center gap-3 py-4 text-sm">
            <span className="min-w-0 flex-1 font-mono text-muted">{item.message_id}</span>
            <a href={`https://mail.google.com/mail/u/0/#all/${item.message_id}`} target="_blank" rel="noopener noreferrer" className="inline-flex items-center gap-1 text-accent hover:underline">在 Gmail 開啟 <ExternalLink className="size-3.5" /></a>
            <button type="button" disabled={busy === item.message_id} onClick={() => void complete(item.message_id)} className="rounded-lg border border-line px-3 py-1.5 hover:bg-soft disabled:opacity-50">{busy === item.message_id ? "處理中…" : "已手動處理"}</button>
          </li>
        ))}
      </ul>
    </main>
  );
}
