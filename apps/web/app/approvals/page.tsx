import type { Metadata } from "next";
import { ApprovalsApp } from "@/components/approvals-app";

export const metadata: Metadata = { title: "待核准 · Mail Agent" };

export default function ApprovalsPage() {
  return <ApprovalsApp />;
}
