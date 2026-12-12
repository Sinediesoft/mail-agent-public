import { createHmac, randomBytes, scryptSync, timingSafeEqual } from "node:crypto";
import { readFileSync } from "node:fs";

export const COOKIE = "mail_agent_session";
const DURATION_SECONDS = 8 * 60 * 60;

export function authRequired() {
  return process.env.NODE_ENV === "production";
}

export function allowedHost(host: string | null) {
  if (!host || !/^[a-z0-9.-]+(?::\d{1,5})?$/i.test(host)) return false;
  const hostname = host.toLowerCase().replace(/:\d{1,5}$/, "");
  return (process.env.WEB_ALLOWED_HOSTS ?? "")
    .split(",")
    .some((allowed) => allowed.trim().toLowerCase() === hostname);
}

function secret(path: string) {
  const file = process.env[path];
  if (!file) throw new Error(`${path} is required`);
  const value = readFileSync(file, "utf8").trim();
  if (!value) throw new Error(`${path} is empty`);
  return value;
}

export function verifyPassword(password: string) {
  const [salt, digest] = secret("WEB_LOGIN_HASH_FILE").split(":");
  if (!salt || !digest || !/^[a-f0-9]{64}$/.test(digest)) throw new Error("Invalid login hash");
  const actual = scryptSync(password, salt, 32);
  return timingSafeEqual(actual, Buffer.from(digest, "hex"));
}

function signature(value: string) {
  return createHmac("sha256", secret("WEB_SESSION_SECRET_FILE")).update(value).digest("base64url");
}

export function makeSession() {
  const payload = `${Math.floor(Date.now() / 1000) + DURATION_SECONDS}.${randomBytes(16).toString("base64url")}`;
  return `${payload}.${signature(payload)}`;
}

export function validSession(cookie: string | undefined) {
  if (!cookie) return false;
  const parts = cookie.split(".");
  if (parts.length !== 3 || !/^\d+$/.test(parts[0]) || !/^[\w-]{22}$/.test(parts[1])) return false;
  const expiry = Number(parts[0]);
  if (!Number.isSafeInteger(expiry) || expiry <= Date.now() / 1000) return false;
  const expected = Buffer.from(signature(`${parts[0]}.${parts[1]}`));
  const actual = Buffer.from(parts[2]);
  return expected.length === actual.length && timingSafeEqual(expected, actual);
}

/** 經 SSH 通道從本機連入時走 HTTP；其他主機名稱（Tailscale 網址）一律 HTTPS。 */
export function plainHttp(host: string | null) {
  return process.env.WEB_TEST_HTTP === "1" || /^(127\.0\.0\.1|localhost)(:\d{1,5})?$/i.test(host ?? "");
}

export function sameOrigin(request: Request) {
  const host = request.headers.get("host");
  const origin = request.headers.get("origin");
  return Boolean(host && origin === `${plainHttp(host) ? "http" : "https"}://${host}`);
}
