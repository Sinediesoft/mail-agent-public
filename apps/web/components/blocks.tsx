"use client";

import { Brain, CheckCircle2, ChevronRight, Loader2, Wrench, XCircle } from "lucide-react";
import type { ToolView } from "@/lib/turns";
import { cn } from "@/lib/cn";

const TOOL_LABELS: Record<string, string> = {
  search_emails: "搜尋信件",
  get_email: "讀信",
  get_thread: "讀討論串",
  calendar_freebusy: "查空檔",
  list_events: "查行程",
  add_labels: "貼標籤",
  archive: "封存",
  create_draft: "建立草稿",
  create_reminder: "建立提醒",
};

function argSummary(name: string, args?: Record<string, unknown>) {
  if (!args) return "";
  const v = args.query ?? args.subject ?? args.title ?? args.labels ?? args.message_id ?? args.thread_id ?? args.time_min;
  if (v === undefined) return "";
  const s = Array.isArray(v) ? v.join("、") : String(v);
  return name === "search_emails" ? `「${s}」` : s;
}

export function ToolBlock({ tool, live }: { tool: ToolView; live: boolean }) {
  const running = live && !tool.result;
  const failed = tool.result?.isError;
  return (
    <details className="group rounded-lg border border-line bg-panel text-sm">
      <summary className="flex cursor-pointer list-none items-center gap-2 px-3 py-2 select-none">
        <ChevronRight className="size-3.5 shrink-0 text-muted transition group-open:rotate-90" />
        <Wrench className="size-3.5 shrink-0 text-muted" />
        <span className="font-medium">{TOOL_LABELS[tool.name] ?? tool.name}</span>
        <span className="truncate text-muted">{argSummary(tool.name, tool.args)}</span>
        <span className="ml-auto shrink-0">
          {running ? (
            <Loader2 className="size-4 animate-spin text-muted" />
          ) : failed ? (
            <XCircle className="size-4 text-danger" />
          ) : tool.result ? (
            <CheckCircle2 className="size-4 text-accent" />
          ) : (
            <span className="text-xs text-muted">未執行</span>
          )}
        </span>
      </summary>
      <div className="space-y-2 border-t border-line px-3 py-2">
        <pre className="overflow-x-auto font-mono text-xs text-muted">{JSON.stringify(tool.args ?? {}, null, 2)}</pre>
        {tool.result && (
          <pre
            className={cn(
              "max-h-72 overflow-auto whitespace-pre-wrap break-words rounded bg-code p-2 font-mono text-xs",
              failed && "text-danger",
            )}
          >
            {tool.result.text}
          </pre>
        )}
      </div>
    </details>
  );
}

export function ThinkingBlock({ text, live }: { text: string; live: boolean }) {
  return (
    <details className="group text-sm text-muted">
      <summary className="flex cursor-pointer list-none items-center gap-1.5 select-none">
        <ChevronRight className="size-3.5 transition group-open:rotate-90" />
        <Brain className="size-3.5" />
        <span>{live ? "思考中…" : "思考過程"}</span>
      </summary>
      <div className="mt-1.5 border-l-2 border-line pl-3 whitespace-pre-wrap leading-6">{text}</div>
    </details>
  );
}
