import { TooltipProvider } from "@/components/ui/Tooltip";
import { useTheme } from "@/hooks/useTheme";
import { Dashboard } from "@/pages/Dashboard";

export default function App() {
  useTheme();
  return (
    <TooltipProvider delayDuration={300}>
      <Dashboard />
    </TooltipProvider>
  );
}
