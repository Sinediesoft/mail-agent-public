import type { Metadata } from "next";
import { SettingsApp } from "@/components/settings-app";

export const metadata: Metadata = { title: "設定 · Mail Agent" };

export default function SettingsPage() {
  return <SettingsApp />;
}
