import { HTMLAttributes } from "react";
import { cn } from "@/lib/utils";

type Variant = "default" | "secondary" | "destructive" | "outline" | "success" | "warning";

interface BadgeProps extends HTMLAttributes<HTMLDivElement> {
  variant?: Variant;
}

const variants: Record<Variant, string> = {
  default:    "bg-primary/10 text-primary border-primary/20",
  secondary:  "bg-secondary text-secondary-foreground border-transparent",
  destructive:"bg-destructive/10 text-destructive border-destructive/20",
  outline:    "border-border text-foreground",
  success:    "bg-success/10 text-success border-success/20",
  warning:    "bg-warning/10 text-warning border-warning/20",
};

export function Badge({ className, variant = "default", ...props }: BadgeProps) {
  return (
    <div
      className={cn(
        "inline-flex items-center rounded-md border px-2 py-0.5 text-xs font-medium",
        variants[variant],
        className,
      )}
      {...props}
    />
  );
}
