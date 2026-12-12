"use client";

// 記憶頁與對話內確認卡（P6-6c，#106）共用

import { useMutation, useQueryClient } from "@tanstack/react-query";
import { ArrowRight, Check } from "lucide-react";
import { useState, type ReactNode } from "react";
import { api, type FeedbackEntry, type MemoryEdit, type MemoryEntry, type RuleCondition } from "@/lib/api";
import { cn } from "@/lib/cn";
import { Button, Primary } from "./settings-app";

// 和 agent/modules/mail/prompts.py 的 CATEGORIES＋OTHER 一致；後端會再檢查
export const CATEGORIES = ["可疑", "會議", "待辦", "需回覆", "帳單", "求職", "通知", "電子報", "其他"];

export function day(iso: string | null) {
  if (!iso) return "—";
  return new Date(iso).toLocaleDateString("zh-TW", { year: "numeric", month: "numeric", day: "numeric" });
}

export function chatLink(id: string) {
  return `/#c=${id}`;
}

export function A({ href, children }: { href: string; children: ReactNode }) {
  const external = href.startsWith("http");
  return (
    <a href={href} className="underline decoration-line underline-offset-2 hover:text-fg"
       {...(external ? { target: "_blank", rel: "noreferrer" } : {})}>
      {children}
    </a>
  );
}

export function Tag({ children, tone = "muted" }: { children: ReactNode; tone?: "muted" | "accent" | "danger" }) {
  return (
    <span className={cn("rounded-md px-1.5 py-0.5 text-xs",
      tone === "accent" && "bg-soft text-accent", tone === "muted" && "bg-code text-muted",
      tone === "danger" && "bg-code text-danger")}>
      {children}
    </span>
  );
}

export function ruleText(r: RuleCondition) {
  const who = r.sender ? (r.sender.includes("@") ? `寄件人 ${r.sender}` : `網域 ${r.sender}`) : null;
  const what = r.subject ? `主旨含「${r.subject}」` : null;
  return { when: [who, what].filter(Boolean).join("、"), then: r.category ? `歸到「${r.category}」` : "只交本地模型（敏感）" };
}

export function useAct() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (fn: () => Promise<unknown>) => fn(),
    onSettled: () => {
      for (const key of ["memories", "episodes", "feedback"]) qc.invalidateQueries({ queryKey: [key] });
    },
  });
}

export type Act = ReturnType<typeof useAct>;

// ---- 編輯（#100：存新版本，舊的封存、可還原） ----

export function Editor({ item, act, onClose }: { item: MemoryEntry; act: Act; onClose: () => void }) {
  const rule = item.rule;
  const [subject, setSubject] = useState(item.subject);
  const [content, setContent] = useState(item.content);
  const [emails, setEmails] = useState(item.emails.join(", "));
  const [sender, setSender] = useState(rule?.sender ?? "");
  const [keyword, setKeyword] = useState(rule?.subject ?? "");
  const [target, setTarget] = useState(rule?.sensitive ? "敏感" : (rule?.category ?? CATEGORIES[0]));

  const body: MemoryEdit = item.layer === "procedural"
    ? { layer: "procedural", sender: sender.trim() || null, subject_keyword: keyword.trim() || null,
        category: target === "敏感" ? null : target, sensitive: target === "敏感" }
    : { layer: "semantic", subject, content,
        emails: emails.split(/[,\s，、]+/).map((e) => e.trim()).filter(Boolean) };

  const save = () => act.mutate(() => api.editMemory(item.id, body).then(onClose));
  const input = "w-full rounded-lg border border-line bg-bg px-2.5 py-1.5 text-sm";
  return (
    <div className="mt-2 space-y-2 rounded-xl border border-line bg-bg/50 p-3">
      {item.layer === "procedural" ? (
        <>
          <label className="block text-xs text-muted">寄件人或網域
            <input className={input} value={sender} onChange={(e) => setSender(e.target.value)} placeholder="bill@example.com 或 example.com" />
          </label>
          <label className="block text-xs text-muted">主旨關鍵字
            <input className={input} value={keyword} onChange={(e) => setKeyword(e.target.value)} placeholder="（可留空）" />
          </label>
          <label className="block text-xs text-muted">符合時
            <select className={input} value={target} onChange={(e) => setTarget(e.target.value)}>
              {CATEGORIES.map((c) => <option key={c} value={c}>歸到「{c}」</option>)}
              <option value="敏感">只交本地模型（敏感）</option>
            </select>
          </label>
        </>
      ) : (
        <>
          <label className="block text-xs text-muted">關於誰或什麼
            <input className={input} value={subject} onChange={(e) => setSubject(e.target.value)} maxLength={100} />
          </label>
          <label className="block text-xs text-muted">內容
            <textarea className={cn(input, "min-h-16")} value={content} onChange={(e) => setContent(e.target.value)} maxLength={300} />
          </label>
          <label className="block text-xs text-muted">相關 email（逗號分隔，可留空）
            <input className={input} value={emails} onChange={(e) => setEmails(e.target.value)} />
          </label>
        </>
      )}
      <div className="flex gap-2">
        <Primary onClick={save} disabled={act.isPending}>
          <Check className="size-4" /> {item.status === "candidate" ? "儲存並確認" : "儲存新版本"}
        </Primary>
        <Button onClick={onClose}>取消</Button>
      </div>
    </div>
  );
}

export function MemoryText({ item, older }: { item: MemoryEntry; older?: MemoryEntry }) {
  if (item.rule) {
    const r = ruleText(item.rule);
    return (
      <div className="flex flex-wrap items-center gap-1.5">
        <span>{r.when}</span>
        <ArrowRight className="size-3.5 text-muted" />
        <span className="font-medium">{r.then}</span>
      </div>
    );
  }
  return (
    <>
      <div><span className="font-medium">{item.subject}</span>：{item.content}</div>
      {item.emails.length > 0 && <div className="mt-0.5 text-xs text-muted">{item.emails.join("、")}</div>}
      {older && <div className="mt-1 text-xs text-muted">要取代 #{older.id}：{older.content}</div>}
    </>
  );
}

export function FeedbackText({ f }: { f: FeedbackEntry }) {
  return (
    <>
      <div className="font-medium">{f.subject ?? "（沒有主旨）"}</div>
      <div className="mt-0.5 flex flex-wrap items-center gap-1.5">
        <span className="text-muted">{f.from_category ?? "未分類"}</span>
        <ArrowRight className="size-3.5 text-muted" />
        <span className="font-medium">{f.to_category}</span>
      </div>
      <div className="mt-1 text-xs text-muted">
        {f.sender ?? "—"}・{f.source === "gmail" ? "在 Gmail 改的" : "在對話改的"}・
        <A href={`https://mail.google.com/mail/u/0/#all/${f.message_id}`}>開信</A>
        {f.conversation_id && <>・<A href={chatLink(f.conversation_id)}>來源對話</A></>}・{day(f.created_at)}
      </div>
    </>
  );
}
