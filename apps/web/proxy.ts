import { NextResponse, type NextRequest } from "next/server";
import { allowedHost, authRequired, COOKIE, validSession } from "./lib/auth";

export function proxy(request: NextRequest) {
  if (!authRequired()) return NextResponse.next();
  const path = request.nextUrl.pathname;
  if (!allowedHost(request.headers.get("host"))) {
    if (path.startsWith("/api/")) return NextResponse.json({ error: "無效的主機名稱" }, { status: 421 });
    return new NextResponse("無效的主機名稱", { status: 421 });
  }
  if (path === "/login" || path === "/api/auth/login") return NextResponse.next();
  try {
    if (validSession(request.cookies.get(COOKIE)?.value)) return NextResponse.next();
  } catch {
    return new NextResponse("登入設定尚未完成", { status: 503 });
  }
  if (path.startsWith("/api/")) return NextResponse.json({ error: "請先登入" }, { status: 401 });
  return NextResponse.redirect(new URL("/login", request.url));
}

export const config = {
  matcher: ["/", "/login", "/approvals/:path*", "/mail/:path*", "/memory/:path*", "/settings/:path*", "/api/:path*"],
};
