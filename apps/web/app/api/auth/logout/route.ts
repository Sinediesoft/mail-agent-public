import { NextResponse } from "next/server";
import { COOKIE, sameOrigin } from "@/lib/auth";

export async function POST(request: Request) {
  if (!sameOrigin(request)) {
    return NextResponse.json({ error: "來源不符" }, { status: 403 });
  }
  const response = NextResponse.json({ ok: true });
  response.cookies.delete(COOKIE);
  return response;
}
