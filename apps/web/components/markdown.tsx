"use client";

import type { Nodes, PhrasingContent } from "mdast";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

function host(href?: string) {
  try {
    return href ? new URL(href).host : "";
  } catch {
    return "";
  }
}

/** 回答裡的單一換行照樣換行；標準 Markdown 會把它併進同一行，逐行列出的日期、主旨就擠在一起。 */
function remarkLineBreaks() {
  const visit = (node: Nodes) => {
    if (!("children" in node)) return;
    node.children = (node.children as Nodes[]).flatMap((child): Nodes[] => {
      if (child.type !== "text") {
        visit(child);
        return [child];
      }
      return child.value
        .split("\n")
        .flatMap((value, i): PhrasingContent[] => [...(i ? [{ type: "break" as const }] : []), { type: "text", value }]);
    }) as typeof node.children;
  };
  return visit;
}

/**
 * 回答的 Markdown。不渲染原始 HTML（react-markdown 預設），也不載入圖片：
 * 模型可能讀到含提示注入的信件，被誘導輸出帶資料的圖片網址，一顯示就把資料送出去。
 */
export function Markdown({ text }: { text: string }) {
  return (
    <div className="prose-chat leading-7 break-words">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkLineBreaks]}
        components={{
          a: ({ href, children }) => (
            <a href={href} target="_blank" rel="noopener noreferrer nofollow" title={href}>
              {children}
              {host(href) && <span className="ml-1 text-xs text-muted">（{host(href)}）</span>}
            </a>
          ),
          img: ({ alt }) => <span className="text-muted">［圖片未載入：{alt || "無說明"}］</span>,
        }}
      >
        {text}
      </ReactMarkdown>
    </div>
  );
}
