import { motion } from "framer-motion";
import { Loader2 } from "lucide-react";

export function LoadingOverlay({ label = "Loading…" }: { label?: string }) {
  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      className="absolute inset-0 z-10 flex flex-col items-center justify-center gap-3 bg-panel/70 backdrop-blur-sm"
    >
      <Loader2 className="h-5 w-5 animate-spin text-accent-gold" />
      <p className="text-xs text-muted">{label}</p>
    </motion.div>
  );
}
