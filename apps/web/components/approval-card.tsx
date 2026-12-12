"use client";

// 送審卡（#149、#150）：收件人、主旨、完整本文，按「核准寄出」就立即寄；LINE 上按過的這裡也會變

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, Mail, RotateCcw, X } from "lucide-react";
import Link from "next/link";
import { useEffect } from "react";
import { api, type ApprovalInfo, type ApprovalStatus } from "@/lib/api";
import type { ToolView } from "@/lib/turns";
import { Tag } from "./memory-shared";
import { Button, Primary } from "./settings-app";

// 和 agent/modules/mail/approval.py 的 request_approval 回傳文字一致
export function approvalRef(tool: ToolView): number | null {
  if (tool.name !== "request_approval" || !tool.result || tool.result.isError) return null;
  const m = tool.result.text.match(/已送審 #(\d+)/);
  return m ? Number(m[1]) : null;
}

const STATE: Record<ApprovalStatus, { label: string; tone: "accent" | "muted" | "danger" }> = {
  pending: { label: "等你核准", tone: "accent" },
  approved: { label: "已核准，寄出中", tone: "accent" },
  sent: { label: "已寄出", tone: "muted" },
  rejected: { label: "不寄了", tone: "muted" },
  expired: { label: "已過期，沒有寄出", tone: "muted" },
  superseded: { label: "已被取代，沒有寄出", tone: "muted" },
  failed: { label: "寄出失敗", tone: "danger" },
};

const VIA = { web: "網頁", line: "LINE" } as const;

/** 送審清單：最近 200 筆。LINE 上按的不會通知網頁，所以定時重抓。 */
export function useApprovals() {
  return useQuery({ queryKey: ["approvals"], queryFn: api.approvals, refetchInterval: 15_000, refetchOnWindowFocus: true });
}

function useApprovalAction() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ id, action }: { id: number; action: "approve" | "reject" | "retry" }) => api.approvalAction(id, action),
    onSettled: () => {
      qc.invalidateQueries({ queryKey: ["approvals"] });
      qc.invalidateQueries({ queryKey: ["context"] });
    },
  });
}

export function ApprovalItem({ a, showConversation = false }: { a: ApprovalInfo; showConversation?: boolean }) {
  const act = useApprovalAction();
  const p = a.payload;
  const state = STATE[a.status];
  const busy = act.isPending;
  return (
    <div className="rounded-lg border border-line bg-panel px-3 py-2.5 text-sm">
      <div className="flex flex-wrap items-center gap-1.5">
        <Mail className="size-3.5 text-muted" />
        <span className="font-medium">{a.action === "reply" ? "回信" : "新信"} #{a.id}</span>
        <Tag tone={state.tone}>
          {busy ? "處理中…" : state.label}
          {!busy && a.decided_via && a.status !== "pending" && a.status !== "expired" && a.status !== "superseded"
            ? `（${VIA[a.decided_via]}）` : ""}
        </Tag>
        {showConversation && a.conversation_id && (
          <Link href={`/#c=${a.conversation_id}`} className="ml-auto text-xs text-muted hover:text-fg">看對話</Link>
        )}
      </div>
      <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-2 gap-y-0.5">
        <dt className="text-muted">收件人</dt>
        <dd className="break-all font-medium">{a.action === "reply" ? p.to_display : p.to.join(", ")}</dd>
        {p.cc.length > 0 && (
          <>
            <dt className="text-muted">副本</dt>
            <dd className="break-all">{p.cc.join(", ")}</dd>
          </>
        )}
        <dt className="text-muted">主旨</dt>
        <dd className="break-words">{p.subject}</dd>
      </dl>
      <div className="mt-2 max-h-96 overflow-y-auto whitespace-pre-wrap rounded-md bg-bg px-3 py-2 leading-6">{p.body}</div>
      {a.status === "failed" && a.error && <div className="mt-1.5 text-xs text-danger">{a.error}</div>}
      {a.status === "pending" && (
        <div className="mt-2 flex flex-wrap items-center gap-1.5">
          <Primary disabled={busy} onClick={() => act.mutate({ id: a.id, action: "approve" })}>
            <Check className="size-4" /> 核准寄出
          </Primary>
          <Button disabled={busy} onClick={() => act.mutate({ id: a.id, action: "reject" })}>
            <X className="size-4" /> 不寄
          </Button>
          <span className="text-xs text-muted">
            {new Date(a.expires_at).toLocaleString("zh-TW", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" })} 前沒按就過期
          </span>
        </div>
      )}
      {a.status === "failed" && (
        <div className="mt-2">
          <Button disabled={busy} onClick={() => act.mutate({ id: a.id, action: "retry" })}
                  title="重試前會先查寄件備份，已寄出的不會再寄">
            <RotateCcw className="size-4" /> 重試
          </Button>
        </div>
      )}
      {act.error && <div className="mt-1.5 text-xs text-danger">{act.error.message}</div>}
    </div>
  );
}

/** 對話裡 request_approval 那一步換成這張卡。 */
export function ApprovalCard({ id }: { id: number }) {
  const { data, error, isFetching, refetch } = useApprovals();
  const a = data?.find((x) => x.id === id);
  const missing = !!data && !a;
  // 執行中剛送審時清單可能是送審前抓的：找不到就重抓一次
  useEffect(() => {
    if (missing) void refetch();
  }, [missing, refetch]);
  if (a) return <ApprovalItem a={a} />;
  return (
    <div className="rounded-lg border border-line bg-panel px-3 py-2 text-sm text-muted">
      送審 #{id}：{error ? "讀取失敗" : !data || isFetching ? "載入中…" : "不在最近 200 筆裡"}
    </div>
  );
}
