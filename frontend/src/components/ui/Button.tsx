import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";

const cn = (...classes: (string | undefined | false | null)[]) =>
  classes.filter(Boolean).join(" ");

const buttonVariants = cva(
  "inline-flex items-center justify-center gap-2 rounded-md text-sm font-medium transition-all duration-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#8B5CF6] disabled:pointer-events-none disabled:opacity-50",
  {
    variants: {
      variant: {
        primary:
          "bg-gradient-to-r from-[#60A5FA] via-[#8B5CF6] to-[#6366F1] text-white font-semibold shadow-[0_4px_14px_rgba(99,102,241,0.35)] hover:brightness-110 hover:shadow-[0_6px_18px_rgba(99,102,241,0.45)]",

        secondary:
          "bg-panel-raised border border-[#6366F1]/40 text-ink hover:border-[#8B5CF6] hover:bg-[#8B5CF6]/10",

        ghost:
          "text-muted hover:text-ink hover:bg-[#8B5CF6]/10",

        outline:
          "border border-[#6366F1]/50 bg-transparent text-ink hover:border-[#8B5CF6] hover:bg-[#8B5CF6]/10",

        danger:
          "bg-danger/10 text-danger border border-danger/30 hover:bg-danger/20",
      },

      size: {
        sm: "h-8 px-3 text-xs",
        md: "h-9 px-4 text-sm",
        lg: "h-10 px-5 text-sm",
        icon: "h-8 w-8",
      },
    },

    defaultVariants: {
      variant: "primary",
      size: "md",
    },
  },
);

export interface ButtonProps
  extends React.ButtonHTMLAttributes<HTMLButtonElement>,
    VariantProps<typeof buttonVariants> {}

export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant, size, ...props }, ref) => (
    <button
      ref={ref}
      className={cn(buttonVariants({ variant, size }), className)}
      {...props}
    />
  ),
);

Button.displayName = "Button";