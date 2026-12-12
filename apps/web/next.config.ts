import path from "node:path";
import type { NextConfig } from "next";

// 決策 #45：瀏覽器只連 Next.js，/api/* 由這裡轉給只聽本機的 Python 服務（同源，不開 CORS）
const agentApi = process.env.AGENT_API_URL ?? "http://127.0.0.1:8100";

const nextConfig: NextConfig = {
  cacheComponents: true,
  partialPrefetching: true,
  poweredByHeader: false,
  // 專案根目錄寫死成這個資料夾：家目錄有別的 package-lock.json，Next 會誤判成 monorepo 根目錄
  outputFileTracingRoot: path.join(__dirname),
  turbopack: {
    root: path.join(__dirname),
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${agentApi}/api/:path*` }];
  },
  async headers() {
    return [
      {
        source: "/:path*",
        headers: [
          { key: "X-Frame-Options", value: "DENY" },
          { key: "Referrer-Policy", value: "no-referrer" },
          { key: "X-Content-Type-Options", value: "nosniff" },
        ],
      },
    ];
  },
};

export default nextConfig;
