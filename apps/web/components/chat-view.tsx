"use client";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, Square } from "lucide-react";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { api, type Conversation, type ModelsPayload, type RunInfo } from "@/lib/api";
import { applyEvent, RUN_EVENT_TYPES, turnsFromMessages, type LiveRun, type Turn, type View } from "@/lib/turns";
import { ApprovalCard, approvalRef } from "./approval-card";
import { ThinkingBlock, ToolBlock } from "./blocks";
import { Composer, type Selection } from "./composer";
import { Markdown } from "./markdown";
import { MemoryCard, memoryRef } from "./memory-card";

const STOP_NOTES: Record<string, string> = {
  max_steps: "到了每次執行的步數上限，回覆可能不完整",
  budget: "到了每次執行的費用上限，回覆可能不完整",
  context: "對話太長，超過這個模型的上下文上限，回覆可能不完整",
  max_tokens: "輸出長度到上限，回覆被截斷",
  refusal: "模型拒絕回答",
  sensitive: "這項工作含敏感內容，已暫停。可在 Gmail 手動處理。",
};

function modelLabel(models: ModelsPayload | undefined, provider: string, model: string) {
  return models?.models.find((m) => (!provider || m.provider === provider) && m.model_id === model)?.label ?? model;
}

/** 訂閱一次執行的 SSE；伺服器結束（end）或執行已不在記憶體（404）時呼叫 onFinish。 */
function useLiveRun(
  runId: string | null,
  firstText: string,
  onFinish: () => void,
  onContext: () => void,
): LiveRun | null {
  const [live, setLive] = useState<LiveRun | null>(null);
  const finish = useRef(onFinish);
  const context = useRef(onContext);
  const text = useRef(firstText);
  useEffect(() => {
    finish.current = onFinish;
    context.current = onContext;
    text.current = firstText;
  });
  useEffect(() => {
    if (!runId) return;
    const fresh = (): LiveRun => ({ runId, userText: text.current, views: [], step: 0 });
    const es = new EventSource(`/api/runs/${runId}/events`);
    for (const type of RUN_EVENT_TYPES) {
      es.addEventListener(type, (e) => {
        const data = JSON.parse((e as MessageEvent).data);
        setLive((l) => applyEvent(l?.runId === runId ? l : fresh(), { type, data }));
      });
    }
    // 上下文檢視器（P5-5）：每步量完或清除／壓縮後重新讀取
    for (const type of ["context", "context_edit"]) es.addEventListener(type, () => context.current());
    es.addEventListener("end", () => {
      es.close();
      finish.current();
    });
    es.onerror = () => {
      if (es.readyState === EventSource.CLOSED) finish.current();
    };
    return () => es.close();
  }, [runId]);
  if (!runId) return null;
  return live?.runId === runId ? live : { runId, userText: firstText, views: [], step: 0 };
}

function Views({ views, live }: { views: View[]; live: boolean }) {
  return (
    <div className="space-y-3">
      {views.map((v, i) => {
        const isLast = i === views.length - 1;
        if (v.kind === "thinking") return <ThinkingBlock key={i} text={v.text} live={live && isLast} />;
        if (v.kind === "tool") {
          const approval = approvalRef(v);
          if (approval !== null) return <ApprovalCard key={v.id} id={approval} />;
          const ref = memoryRef(v);
          return ref ? <MemoryCard key={v.id} memRef={ref} /> : <ToolBlock key={v.id} tool={v} live={live} />;
        }
        return <Markdown key={i} text={v.text} />;
      })}
    </div>
  );
}

function RunFooter({ run, models }: { run: RunInfo; models?: ModelsPayload }) {
  const note =
    run.status === "stopped"
      ? "已停止"
      : run.status === "interrupted"
        ? "執行中斷（服務重新啟動）"
        : run.status === "error"
          ? `錯誤：${run.error ?? "未知"}`
          : run.stop
            ? run.stop === "sensitive" && run.provider === "hermes" && run.model === "migration-probe"
              ? "這封測試信含敏感內容，已暫停查信。"
              : STOP_NOTES[run.stop]
            : undefined;
  return (
    <div className="mt-2 space-y-1 text-xs text-muted">
      {note && (
        <div className={run.status === "error" ? "flex items-start gap-1 text-danger" : "flex items-start gap-1"}>
          <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
          <span className="break-all">{note}</span>
        </div>
      )}
      <div>
        {modelLabel(models, run.provider, run.model)} · {run.steps} 步 · US${Number(run.cost_usd).toFixed(4)}
      </div>
    </div>
  );
}

function UserBubble({ text }: { text: string }) {
  return (
    <div className="flex justify-end">
      <div className="max-w-[85%] rounded-2xl bg-soft px-4 py-2.5 whitespace-pre-wrap leading-7">{text}</div>
    </div>
  );
}

export function ChatView({
  conversationId,
  models,
  onCreate,
}: {
  conversationId: string | null;
  models?: ModelsPayload;
  onCreate: (id: string) => void;
}) {
  const qc = useQueryClient();
  const { data: convo, error } = useQuery({
    queryKey: ["conversation", conversationId],
    queryFn: () => api.conversation(conversationId!),
    enabled: !!conversationId,
  });
  const [started, setStarted] = useState<{ runId: string; text: string; conversationId: string } | null>(null);
  const [sendError, setSendError] = useState<string | null>(null);
  const [draftSelection, setDraftSelection] = useState<Selection | null>(null); // null＝沒選過，用伺服器的預設

  const activeRun =
    (started?.conversationId === conversationId ? started?.runId : null) ?? convo?.active_run ?? null;

  const onFinish = useCallback(async () => {
    await qc.refetchQueries({ queryKey: ["conversation", conversationId] });
    qc.invalidateQueries({ queryKey: ["conversations"] });
    qc.invalidateQueries({ queryKey: ["context", conversationId] });
    // 這次執行可能送審了信、提了記憶：核准卡、確認卡、側欄數字重抓（#107）
    qc.invalidateQueries({ queryKey: ["approvals"] });
    qc.invalidateQueries({ queryKey: ["memories"] });
    qc.invalidateQueries({ queryKey: ["feedback"] });
    setStarted(null);
  }, [qc, conversationId]);
  const contextId = started?.conversationId ?? conversationId;
  const onContext = useCallback(() => {
    qc.invalidateQueries({ queryKey: ["context", contextId] });
  }, [qc, contextId]);

  const live = useLiveRun(activeRun, started?.runId === activeRun ? started.text : "", onFinish, onContext);
  const turns = useMemo<Turn[]>(() => (convo ? turnsFromMessages(convo.messages, activeRun) : []), [convo, activeRun]);
  const runs = useMemo(() => new Map((convo?.runs ?? []).map((r) => [r.id, r])), [convo]);

  // 捲動：使用者在底部附近時跟著新內容往下
  const scroller = useRef<HTMLDivElement>(null);
  const stick = useRef(true);
  useLayoutEffect(() => {
    const el = scroller.current;
    if (el && stick.current) el.scrollTop = el.scrollHeight;
  }, [turns, live]);

  const selection: Selection = convo
    ? { mode: convo.mode, model: convo.model }
    : (draftSelection ?? { mode: models?.default_mode ?? "balanced", model: models?.default_model ?? null });

  async function select(next: Selection) {
    if (!convo) return setDraftSelection(next);
    const body = next.model ? { model: next.model } : { mode: next.mode };
    const updated = await api.update(convo.id, body);
    qc.setQueryData<Conversation>(["conversation", convo.id], (c) => (c ? { ...c, ...updated } : c));
    qc.invalidateQueries({ queryKey: ["conversations"] });
  }

  async function send(text: string) {
    setSendError(null);
    try {
      let id = conversationId;
      if (!id) {
        const created = await api.create(
          draftSelection ? { mode: draftSelection.mode, model: draftSelection.model ?? undefined } : {},
        );
        id = created.id;
      }
      const r = await api.send(id, text);
      stick.current = true;
      setStarted({ runId: r.run_id, text, conversationId: id });
      if (id !== conversationId) onCreate(id);
      qc.invalidateQueries({ queryKey: ["conversations"] });
    } catch (e) {
      setSendError(e instanceof Error ? e.message : String(e));
      throw e;
    }
  }

  const empty = !conversationId || (convo && turns.length === 0 && !live);

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div
        ref={scroller}
        onScroll={(e) => {
          const el = e.currentTarget;
          stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
        }}
        className="min-h-0 flex-1 overflow-y-auto"
      >
        <div className="mx-auto w-full max-w-3xl space-y-8 px-4 py-6">
          {error && <div className="text-danger">讀取對話失敗：{String((error as Error).message)}</div>}
          {empty && !error && (
            <div className="pt-24 text-center text-muted">
              <div className="text-2xl font-semibold text-fg">有什麼要我處理的？</div>
              <div className="mt-2 text-sm">
                {selection.model?.startsWith("hermes/")
                  ? "這個模型只讀得到 104 人力銀行寄來的信。要查其他信或行程，請從右下角換模型。"
                  : "可以請我找信、整理往來、查行程，或幫你擬回覆草稿。"}
              </div>
            </div>
          )}
          {turns.map((t) => (
            <div key={t.key} className="space-y-4">
              <UserBubble text={t.userText} />
              <Views views={t.views} live={false} />
              {t.runId && runs.get(t.runId) && <RunFooter run={runs.get(t.runId)!} models={models} />}
            </div>
          ))}
          {live && (
            <div className="space-y-4">
              <UserBubble text={live.userText} />
              <Views views={live.views} live={!live.done} />
              {!live.done && (
                <div className="flex items-center gap-2 text-xs text-muted">
                  <span className="inline-block size-2 animate-pulse rounded-full bg-accent" />
                  {live.model ? `${modelLabel(models, "", live.model)} · ` : ""}第 {Math.max(live.step, 1)} 步
                </div>
              )}
            </div>
          )}
        </div>
      </div>
      <div className="mx-auto w-full max-w-3xl px-4 pb-4">
        {models?.capped && (
          <div className="mb-2 flex items-center gap-1.5 text-sm text-danger">
            <AlertTriangle className="size-4 shrink-0" /> 本月費用已達上限，對話一律改用快速模式（可到設定調整上限）
          </div>
        )}
        {sendError && <div className="mb-2 text-sm text-danger">{sendError}</div>}
        <Composer
          running={!!activeRun}
          onSend={send}
          onStop={async () => {
            if (activeRun) await api.stop(activeRun);
          }}
          models={models}
          selection={selection}
          onSelect={select}
        />
        {live?.done === undefined && activeRun && (
          <div className="mt-1 flex items-center justify-center gap-1 text-xs text-muted">
            <Square className="size-3" /> 關掉這個分頁也會繼續執行，回來就看得到結果
          </div>
        )}
      </div>
    </div>
  );
}
