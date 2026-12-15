import * as React from "react";
import { cn } from "@/lib/utils";

export interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  variant?: "neutral" | "accent" | "success" | "warning" | "danger";
}

export function Badge({ className, variant = "neutral", ...props }: BadgeProps) {
  const variants: Record<NonNullable<BadgeProps["variant"]>, string> = {
    neutral: "bg-[#F5F5F7] text-[#424245] border-[#E5E5EA]",
    accent: "bg-[#EEF5FD] text-[#0071E3] border-[#C7E0FA]",
    success: "bg-[#F2F9F4] text-[#1B6E35] border-[#CDE7D4]",
    warning: "bg-[#FFF9EC] text-[#8A5300] border-[#F3DEC0]",
    danger: "bg-[#FEF3F2] text-[#B42318] border-[#F6D0CD]",
  };
  return (
    <span
      className={cn(
        "inline-flex items-center rounded-full border px-2.5 py-0.5 text-[11px] font-medium",
        variants[variant],
        className
      )}
      {...props}
    />
  );
}
