import type { Metadata } from "next";
import { MemoryApp } from "@/components/memory-app";

export const metadata: Metadata = { title: "記憶 · Mail Agent" };

export default function MemoryPage() {
  return <MemoryApp />;
}
