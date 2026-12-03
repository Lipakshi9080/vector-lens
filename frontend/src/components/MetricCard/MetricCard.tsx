import type { LucideIcon } from "lucide-react";
import { cn } from "@/utils/cn";

export interface MetricCardProps {
  label: string;
  value: string;
  icon?: LucideIcon;
  accent?: boolean;
  className?: string;
}

export function MetricCard({ label, value, icon: Icon, accent, className }: MetricCardProps) {
  return (
    <div
      className={cn(
        "flex flex-col gap-1 rounded-md border border-border bg-panel-raised px-3 py-2",
        className
      )}
    >
      <div className="flex items-center gap-1.5 text-[10px] font-medium uppercase tracking-wider text-muted">
        {Icon && <Icon className="h-3 w-3" />}
        {label}
      </div>
      <div
        className={cn(
          "font-mono text-sm font-semibold mono-tabular",
          accent ? "text-[#A78BFA]" : "text-ink"
        )}
      >
        {value}
      </div>
    </div>
  );
}
