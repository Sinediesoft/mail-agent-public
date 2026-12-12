import { NextResponse } from "next/server";
import { authRequired, COOKIE, makeSession, plainHttp, sameOrigin, verifyPassword } from "@/lib/auth";

export async function POST(request: Request) {
  if (!authRequired()) return NextResponse.json({ error: "登入只在正式模式啟用" }, { status: 404 });
  if (!sameOrigin(request)) {
    return NextResponse.json({ error: "來源不符" }, { status: 403 });
  }
  const body = await request.json().catch(() => null);
  const password = body?.password;
  if (typeof password !== "string" || password.length > 256) {
    return NextResponse.json({ error: "請輸入密碼" }, { status: 400 });
  }
  try {
    if (!verifyPassword(password)) return NextResponse.json({ error: "密碼錯誤" }, { status: 401 });
    const response = NextResponse.json({ ok: true });
    response.cookies.set(COOKIE, makeSession(), {
      httpOnly: true, sameSite: "strict", secure: !plainHttp(request.headers.get("host")),
      path: "/", maxAge: 8 * 60 * 60,
    });
    return response;
  } catch {
    return NextResponse.json({ error: "登入設定尚未完成" }, { status: 503 });
  }
}
