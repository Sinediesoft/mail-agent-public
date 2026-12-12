// 把資料庫的訊息與即時事件整理成畫面上的「一輪」：使用者的話＋Agent 這次執行的思考、工具、回答

import type { Block, RunInfo, StoredMessage } from "./api";

export type ToolView = {
  kind: "tool";
  id: string;
  name: string;
  args?: Record<string, unknown>;
  result?: { text: string; isError: boolean };
};
export type View = { kind: "text"; text: string } | { kind: "thinking"; text: string } | ToolView;

export type Turn = { key: string; userText: string; runId: string | null; views: View[] };

function attachResult(views: View[], callId: string, text: string, isError: boolean) {
  const tool = views.find((v): v is ToolView => v.kind === "tool" && v.id === callId);
  if (tool) tool.result = { text, isError };
}

function isUserText(m: StoredMessage) {
  return m.role === "user" && m.blocks.some((b) => b.type === "text");
}

/** hideRun：正在執行的那次由即時事件畫，資料庫裡已存的部分先藏起來，避免畫兩次。 */
export function turnsFromMessages(messages: StoredMessage[], hideRun?: string | null): Turn[] {
  const turns: Turn[] = [];
  for (const m of messages) {
    if (hideRun && m.run_id === hideRun) continue;
    if (isUserText(m)) {
      const text = m.blocks.map((b) => (b.type === "text" ? b.text : "")).join("");
      turns.push({ key: `m${m.id}`, userText: text, runId: m.run_id, views: [] });
      continue;
    }
    const turn = turns.at(-1);
    if (!turn) continue;
    for (const b of m.blocks) addBlock(turn.views, b);
  }
  return turns;
}

function addBlock(views: View[], b: Block) {
  switch (b.type) {
    case "text":
      views.push({ kind: "text", text: b.text });
      break;
    case "thinking":
      views.push({ kind: "thinking", text: b.text });
      break;
    case "tool_call":
      views.push({ kind: "tool", id: b.id, name: b.name, args: b.arguments });
      break;
    case "tool_result":
      attachResult(views, b.call_id, b.text, b.is_error);
      break;
  }
}

// ---- 即時事件（SSE，agent/core/chat.py 的 handle.emit） ----

export type RunDone = { status: RunInfo["status"]; stop: string | null; steps: number; cost_usd: string; error: string | null };

export type LiveRun = {
  runId: string;
  userText: string;
  model?: string;
  views: View[];
  step: number;
  done?: RunDone;
};

export type RunEvent = { type: string; data: Record<string, unknown> };

export function applyEvent(live: LiveRun, ev: RunEvent): LiveRun {
  const views = live.views.slice();
  const last = views.at(-1);
  const d = ev.data;
  switch (ev.type) {
    case "run_start":
      return { ...live, userText: String(d.text ?? live.userText), model: String(d.model ?? "") };
    case "step":
      return { ...live, step: Number(d.step) };
    case "text":
    case "thinking": {
      const kind = ev.type;
      if (last && last.kind === kind) views[views.length - 1] = { kind, text: last.text + String(d.text) };
      else views.push({ kind, text: String(d.text) });
      return { ...live, views };
    }
    case "tool_call_start":
      views.push({ kind: "tool", id: String(d.id), name: String(d.name) });
      return { ...live, views };
    case "tool_call": {
      const i = views.findIndex((v) => v.kind === "tool" && v.id === d.id);
      const tool: ToolView = { kind: "tool", id: String(d.id), name: String(d.name), args: d.arguments as Record<string, unknown> };
      if (i >= 0) views[i] = { ...(views[i] as ToolView), args: tool.args };
      else views.push(tool);
      return { ...live, views };
    }
    case "tool_result": {
      const i = views.findIndex((v) => v.kind === "tool" && v.id === d.call_id);
      if (i >= 0) views[i] = { ...(views[i] as ToolView), result: { text: String(d.text), isError: Boolean(d.is_error) } };
      return { ...live, views };
    }
    case "run_done":
      return { ...live, done: d as unknown as RunDone };
    default:
      return live;
  }
}

export const RUN_EVENT_TYPES = ["run_start", "step", "text", "thinking", "tool_call_start", "tool_call", "tool_result", "usage", "run_done"];
