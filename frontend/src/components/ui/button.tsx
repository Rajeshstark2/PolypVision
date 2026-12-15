import * as React from "react";
import { cn } from "@/lib/utils";

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "primary" | "secondary" | "ghost" | "danger";
  size?: "sm" | "md" | "lg";
}

export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant = "secondary", size = "md", ...props }, ref) => {
    const variants: Record<NonNullable<ButtonProps["variant"]>, string> = {
      primary:
        "bg-[#0071E3] text-white border border-[#0071E3] hover:bg-[#005BBF] hover:border-[#005BBF] shadow-xs",
      secondary:
        "bg-white text-[#1D1D1F] border border-[#D2D2D7] hover:bg-[#FAFAFC] hover:border-[#AEAEB2]",
      ghost:
        "bg-transparent text-[#424245] border border-transparent hover:bg-[#F2F2F7] hover:text-[#1D1D1F]",
      danger:
        "bg-white text-[#B42318] border border-[#E4B4B0] hover:bg-[#FEF3F2]",
    };
    const sizes: Record<NonNullable<ButtonProps["size"]>, string> = {
      sm: "h-8 px-3 text-xs rounded-md",
      md: "h-9 px-4 text-sm rounded-lg",
      lg: "h-10 px-5 text-sm rounded-lg",
    };

    return (
      <button
        ref={ref}
        className={cn(
          "inline-flex items-center justify-center gap-2 font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0071E3]/40 disabled:pointer-events-none disabled:opacity-50",
          variants[variant],
          sizes[size],
          className
        )}
        {...props}
      />
    );
  }
);
Button.displayName = "Button";
