import { ButtonHTMLAttributes, forwardRef } from "react";
import { cn } from "@/lib/utils";

type Variant = "default" | "secondary" | "destructive" | "outline" | "ghost";
type Size = "sm" | "md" | "lg" | "icon";

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: Variant;
  size?: Size;
}

const variants: Record<Variant, string> = {
  default:    "bg-primary text-primary-foreground hover:bg-primary/90",
  secondary:  "bg-secondary text-secondary-foreground hover:bg-secondary/80",
  destructive:"bg-destructive text-destructive-foreground hover:bg-destructive/90",
  outline:    "border border-border bg-transparent hover:bg-accent hover:text-accent-foreground",
  ghost:      "hover:bg-accent hover:text-accent-foreground",
};

const sizes: Record<Size, string> = {
  sm:   "h-8  px-3 text-sm",
  md:   "h-9  px-4 text-sm",
  lg:   "h-10 px-6 text-base",
  icon: "h-9  w-9",
};

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant = "default", size = "md", ...props }, ref) => (
    <button
      ref={ref}
      className={cn(
        "inline-flex items-center justify-center gap-2 rounded-md font-medium transition-colors",
        "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background",
        "disabled:pointer-events-none disabled:opacity-50",
        variants[variant],
        sizes[size],
        className,
      )}
      {...props}
    />
  ),
);
Button.displayName = "Button";
