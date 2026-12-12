"use client";

import { ArrowUp, Check, ChevronDown, Square } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { ModelsPayload } from "@/lib/api";
import { cn } from "@/lib/cn";

/** 對話的模型選擇：model（provider/model_id）有值時優先於模式。 */
export type Selection = { mode: string; model: string | null };

function selectionLabel(models: ModelsPayload | undefined, s: Selection) {
  if (s.model) {
    const [provider, ...rest] = s.model.split("/");
    const id = rest.join("/");
    return models?.models.find((m) => m.provider === provider && m.model_id === id)?.label ?? id;
  }
  const mode = models?.modes.find((m) => m.id === s.mode);
  if (!mode) return s.mode;
  return mode.model ? `${mode.label}・${mode.model.label}` : `${mode.label}・未連線`;
}

function ModeMenu({
  models,
  selection,
  onSelect,
}: {
  models?: ModelsPayload;
  selection: Selection;
  onSelect: (s: Selection) => void;
}) {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent) => {
      if (!box.current?.contains(e.target as Node)) setOpen(false);
    };
    const esc = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", esc);
    return () => {
      document.removeEventListener("mousedown", close);
      document.removeEventListener("keydown", esc);
    };
  }, [open]);

  const pick = (s: Selection) => {
    onSelect(s);
    setOpen(false);
  };

  return (
    <div ref={box} className="relative">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="flex items-center gap-1 rounded-md px-2 py-1 text-sm text-muted hover:bg-bg hover:text-fg"
        aria-haspopup="menu"
        aria-expanded={open}
      >
        {selectionLabel(models, selection)}
        <ChevronDown className="size-3.5" />
      </button>
      {open && models && (
        <div
          role="menu"
          className="absolute right-0 bottom-full z-20 mb-2 max-h-[70vh] w-72 overflow-y-auto rounded-xl border border-line bg-panel p-1.5 text-sm shadow-lg"
        >
          <div className="px-2 pt-1 pb-1 text-xs text-muted">模式</div>
          {models.modes.map((m) => {
            const active = !selection.model && selection.mode === m.id;
            return (
              <button
                key={m.id}
                role="menuitemradio"
                aria-checked={active}
                disabled={!m.available}
                onClick={() => pick({ mode: m.id, model: null })}
                className="flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-left enabled:hover:bg-bg disabled:opacity-45"
              >
                <span className="w-24 shrink-0">{m.label}</span>
                <span className="truncate text-xs text-muted">
                  {m.model ? (m.id === "auto" ? `對話用${m.model.label}` : m.model.label) : "未連線"}
                </span>
                {active && <Check className="ml-auto size-4 shrink-0 text-accent" />}
              </button>
            );
          })}
          <div className="mx-2 my-1.5 border-t border-line" />
          <div className="px-2 pb-1 text-xs text-muted">指定模型</div>
          {models.models.map((m) => {
            const key = `${m.provider}/${m.model_id}`;
            const active = selection.model === key;
            return (
              <button
                key={key}
                role="menuitemradio"
                aria-checked={active}
                disabled={!m.selectable}
                onClick={() => pick({ mode: selection.mode, model: key })}
                className="flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-left enabled:hover:bg-bg disabled:opacity-45"
              >
                <span className="truncate">{m.label}</span>
                <span className="ml-auto shrink-0 text-xs text-muted">{m.note ?? m.provider}</span>
                {active && <Check className="size-4 shrink-0 text-accent" />}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}

export function Composer({
  running,
  onSend,
  onStop,
  models,
  selection,
  onSelect,
}: {
  running: boolean;
  onSend: (text: string) => Promise<void>;
  onStop: () => Promise<void>;
  models?: ModelsPayload;
  selection: Selection;
  onSelect: (s: Selection) => void;
}) {
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const area = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const el = area.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 240)}px`;
  }, [text]);

  async function submit() {
    const t = text.trim();
    if (!t || running || busy) return;
    setBusy(true);
    try {
      await onSend(t);
      setText("");
    } catch {
      // 錯誤由上層顯示，保留使用者打的字
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="rounded-2xl border border-line bg-panel shadow-sm focus-within:border-muted">
      {models?.models.find((m) => `${m.provider}/${m.model_id}` === selection.model)?.examples?.map((example) => (
        <button key={example} type="button" disabled={running || busy}
          className="mt-2 ml-2 rounded-md border border-line px-2 py-1 text-sm hover:bg-soft"
          onClick={() => { setText(example); area.current?.focus(); }}>
          {example}
        </button>
      ))}
      <textarea
        ref={area}
        value={text}
        rows={1}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          // 注音、倉頡選字時按 Enter 是確認選字，不是送出
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            void submit();
          }
        }}
        placeholder={running ? "執行中，可以先打下一句…" : "回覆，或交代新任務…（Enter 送出、Shift+Enter 換行）"}
        className="block w-full resize-none bg-transparent px-4 pt-3 pb-1 leading-7 outline-none placeholder:text-muted"
      />
      <div className="flex items-center justify-end gap-1 px-2 pb-2">
        <ModeMenu models={models} selection={selection} onSelect={onSelect} />
        {running ? (
          <button
            type="button"
            onClick={() => void onStop()}
            className="flex size-8 items-center justify-center rounded-full bg-fg text-bg"
            aria-label="停止"
            title="停止"
          >
            <Square className="size-3.5 fill-current" />
          </button>
        ) : (
          <button
            type="button"
            onClick={() => void submit()}
            disabled={!text.trim() || busy}
            className={cn(
              "flex size-8 items-center justify-center rounded-full bg-accent text-accent-fg disabled:opacity-35",
            )}
            aria-label="送出"
            title="送出"
          >
            <ArrowUp className="size-4" />
          </button>
        )}
      </div>
    </div>
  );
}
