import { motion } from "framer-motion";
import type { LucideIcon } from "lucide-react";

export interface EmptyStateProps {
  icon: LucideIcon;
  title: string;
  description?: string;
}

export function EmptyState({ icon: Icon, title, description }: EmptyStateProps) {
  return (
    <motion.div
      initial={{ opacity: 0, scale: 0.96 }}
      animate={{ opacity: 1, scale: 1 }}
      transition={{ duration: 0.25 }}
      className="flex h-full flex-col items-center justify-center gap-2 px-6 text-center"
    >
      <div className="flex h-10 w-10 items-center justify-center rounded-full border border-border bg-panel-raised text-accent-gold">
        <Icon className="h-4 w-4" />
      </div>
      <p className="font-display text-sm font-medium text-ink">{title}</p>
      {description && <p className="max-w-xs text-xs text-muted">{description}</p>}
    </motion.div>
  );
}
