import { AlertTriangle, RefreshCw, WifiOff } from "lucide-react";
import { Button } from "@/components/ui/Button";

export interface ErrorCardProps {
  message: string;
  onRetry?: () => void;
  variant?: "error" | "offline";
}

export function ErrorCard({ message, onRetry, variant = "error" }: ErrorCardProps) {
  const Icon = variant === "offline" ? WifiOff : AlertTriangle;

  return (
    <div className="flex max-w-sm flex-col items-center gap-3 rounded-card border border-danger/30 bg-danger/5 p-6 text-center">
      <Icon className="h-5 w-5 text-danger" />
      <div>
        <p className="text-sm font-medium text-ink">
          {variant === "offline" ? "Backend unreachable" : "Something went wrong"}
        </p>
        <p className="mt-1 text-xs text-muted">{message}</p>
      </div>
      {onRetry && (
        <Button variant="outline" size="sm" onClick={onRetry}>
          <RefreshCw className="h-3.5 w-3.5" />
          Try again
        </Button>
      )}
    </div>
  );
}
