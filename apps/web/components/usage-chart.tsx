"use client";

import { useState } from "react";
import type { UsagePayload } from "@/lib/api";

export const PURPOSE_LABELS: Record<string, string> = {
  chat: "對話",
  triage: "判讀",
  eval: "評估",
  dev: "開發測試",
  draft: "擬稿",
  digest: "摘要",
  planning: "規劃",
};

// 圖上只分 4 類（超過就併成「其他」），顏色跟著類別固定，不跟排名
const GROUPS = [
  { key: "chat", label: "對話", color: "var(--series-1)" },
  { key: "triage", label: "判讀", color: "var(--series-2)" },
  { key: "eval", label: "評估", color: "var(--series-3)" },
  { key: "other", label: "其他", color: "var(--series-4)" },
] as const;

function group(purpose: string) {
  return GROUPS.some((g) => g.key === purpose) ? purpose : "other";
}

export function usd(value: string | number, digits = 2) {
  const n = Number(value);
  if (n > 0 && n < 0.01) return `US$${n.toFixed(4)}`;
  return `US$${n.toFixed(digits)}`;
}

function niceMax(v: number) {
  if (v <= 0) return 0.01;
  const p = 10 ** Math.floor(Math.log10(v));
  return [1, 2, 2.5, 5, 10].map((m) => m * p).find((m) => m >= v)!;
}

/** 每日費用（台北時間），依用途堆疊；滑鼠移到某天看明細。 */
export function DailyCostChart({ days }: { days: UsagePayload["days"] }) {
  const [hover, setHover] = useState<number | null>(null);
  const rows = days.map((d) => {
    const parts: Record<string, number> = {};
    for (const [purpose, cost] of Object.entries(d.by_purpose)) {
      const g = group(purpose);
      parts[g] = (parts[g] ?? 0) + Number(cost);
    }
    return { date: d.date, parts, total: Object.values(parts).reduce((a, b) => a + b, 0) };
  });
  const max = niceMax(Math.max(...rows.map((r) => r.total), 0));
  const h = hover !== null ? rows[hover] : null;

  return (
    <div>
      <div className="mb-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted" aria-label="圖例">
        {GROUPS.map((g) => (
          <span key={g.key} className="flex items-center gap-1.5">
            <span className="inline-block size-2.5 rounded-sm" style={{ background: g.color }} />
            {g.label}
          </span>
        ))}
      </div>
      <div className="relative flex gap-2">
        {/* 縱軸：0、一半、最大值；格線放淡 */}
        <div className="flex h-40 w-14 shrink-0 flex-col justify-between text-right text-[11px] text-muted tabular-nums">
          <span>{usd(max)}</span>
          <span>{usd(max / 2)}</span>
          <span>0</span>
        </div>
        <div className="relative h-40 min-w-0 flex-1">
          {[0, 0.5, 1].map((f) => (
            <div key={f} className="absolute inset-x-0 border-t border-line" style={{ top: `${f * 100}%` }} />
          ))}
          <div className="absolute inset-0 flex items-end gap-[2px]" onMouseLeave={() => setHover(null)}>
            {rows.map((r, i) => (
              <div
                key={r.date}
                className="flex h-full min-w-0 flex-1 cursor-default flex-col justify-end"
                onMouseEnter={() => setHover(i)}
                aria-label={`${r.date} ${usd(r.total, 4)}`}
              >
                <div
                  className="flex flex-col-reverse gap-[2px]"
                  style={{ height: `${(r.total / max) * 100}%`, opacity: hover === null || hover === i ? 1 : 0.45 }}
                >
                  {GROUPS.filter((g) => r.parts[g.key]).map((g, j, shown) => (
                    <div
                      key={g.key}
                      className={j === shown.length - 1 ? "rounded-t-[4px]" : ""}
                      style={{ flexGrow: r.parts[g.key], flexBasis: 0, minHeight: 1, background: g.color }}
                    />
                  ))}
                </div>
              </div>
            ))}
          </div>
          {h && hover !== null && (
            <div
              className="pointer-events-none absolute -top-2 z-10 w-44 -translate-y-full rounded-lg border border-line bg-panel p-2 text-xs shadow-md"
              style={{ left: `clamp(0px, calc(${((hover + 0.5) / rows.length) * 100}% - 88px), calc(100% - 176px))` }}
            >
              <div className="mb-1 font-medium">
                {h.date.slice(5).replace("-", "/")} · {usd(h.total, 4)}
              </div>
              {GROUPS.filter((g) => h.parts[g.key]).map((g) => (
                <div key={g.key} className="flex items-center gap-1.5 text-muted">
                  <span className="inline-block size-2 rounded-sm" style={{ background: g.color }} />
                  <span>{g.label}</span>
                  <span className="ml-auto tabular-nums text-fg">{usd(h.parts[g.key], 4)}</span>
                </div>
              ))}
              {h.total === 0 && <div className="text-muted">沒有用量</div>}
            </div>
          )}
        </div>
      </div>
      <div className="mt-1 ml-16 flex text-[11px] text-muted">
        {rows.map((r, i) => (
          <span key={r.date} className="min-w-0 flex-1 text-center whitespace-nowrap">
            {i % 5 === (rows.length - 1) % 5 ? `${Number(r.date.slice(5, 7))}/${Number(r.date.slice(8))}` : ""}
          </span>
        ))}
      </div>
    </div>
  );
}
