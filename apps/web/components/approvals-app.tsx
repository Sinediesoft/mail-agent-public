"use client";

import { ArrowLeft } from "lucide-react";
import Link from "next/link";
import { ApprovalItem, useApprovals } from "./approval-card";

const RECENT = 20;

export function ApprovalsApp() {
  const { data, error, isLoading } = useApprovals();
  const pending = data?.filter((a) => a.status === "pending") ?? [];
  const done = data?.filter((a) => a.status !== "pending").slice(0, RECENT) ?? [];
  return (
    <main className="mx-auto max-w-3xl px-4 py-8">
      <Link href="/" className="inline-flex items-center gap-1 text-sm text-muted hover:text-fg"><ArrowLeft className="size-4" /> 返回對話</Link>
      <h1 className="mt-6 text-2xl font-semibold">待核准</h1>
      <p className="mt-2 text-sm text-muted">AI 擬好、等你決定要不要寄的信。按「核准寄出」就立即寄出；LINE 對話送審的也在這裡。</p>
      {isLoading && <p className="mt-6 text-sm text-muted">載入中…</p>}
      {error && <p role="alert" className="mt-6 text-sm text-danger">{String(error)}</p>}
      {data && pending.length === 0 && <p className="mt-6 text-sm text-muted">目前沒有等你核准的信。</p>}
      <div className="mt-6 space-y-3">
        {pending.map((a) => <ApprovalItem key={a.id} a={a} showConversation />)}
      </div>
      {done.length > 0 && (
        <>
          <h2 className="mt-10 text-sm font-medium text-muted">最近處理的 {done.length} 筆</h2>
          <div className="mt-3 space-y-3">
            {done.map((a) => <ApprovalItem key={a.id} a={a} showConversation />)}
          </div>
        </>
      )}
    </main>
  );
}
