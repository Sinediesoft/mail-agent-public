"use client";

import { useState } from "react";

export default function Login() {
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      const response = await fetch("/api/auth/login", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ password }),
      });
      if (!response.ok) {
        const body = await response.json();
        setError(body.error ?? "登入失敗");
        return;
      }
      window.location.replace("/");
    } catch {
      setError("無法連到登入服務");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="flex min-h-full items-center justify-center px-4">
      <form onSubmit={submit} className="w-full max-w-sm rounded-2xl border border-line bg-panel p-6 shadow-sm">
        <h1 className="text-xl font-semibold">Mail Agent 登入</h1>
        <label htmlFor="password" className="mt-6 block text-sm">密碼</label>
        <input id="password" type="password" autoComplete="current-password" required
          value={password} onChange={(event) => setPassword(event.target.value)}
          className="mt-2 w-full rounded-lg border border-line bg-bg px-3 py-2 outline-none focus:border-accent" />
        {error && <p role="alert" className="mt-3 text-sm text-danger">{error}</p>}
        <button type="submit" disabled={busy} className="mt-5 w-full rounded-lg bg-accent px-4 py-2 text-accent-fg disabled:opacity-50">
          {busy ? "登入中…" : "登入"}
        </button>
      </form>
    </main>
  );
}
