import type { Metadata } from "next";
import { PausedMailApp } from "@/components/paused-mail-app";

export const metadata: Metadata = { title: "待手動處理 · Mail Agent" };

export default function MailPage() {
  return <PausedMailApp />;
}
