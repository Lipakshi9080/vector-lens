import { Moon, Sun } from "lucide-react";
import { useTheme } from "@/hooks/useTheme";

export function ThemeToggle() {
  const { theme, toggleTheme } = useTheme();

  const isDark = theme === "dark";

  return (
    <button
      type="button"
      onClick={toggleTheme}
      aria-label={isDark ? "Switch to light mode" : "Switch to dark mode"}
      title={isDark ? "Switch to light mode" : "Switch to dark mode"}
      className="
        flex
        h-7
        w-7
        items-center
        justify-center
        rounded-full
        bg-gradient-to-r
        from-[#60A5FA]
        via-[#8B5CF6]
        to-[#6366F1]
        text-white
        shadow-[0_3px_10px_rgba(99,102,241,0.35)]
        transition-all
        duration-200
        hover:brightness-110
        hover:shadow-[0_4px_14px_rgba(99,102,241,0.5)]
        focus-visible:outline-none
        focus-visible:ring-2
        focus-visible:ring-[#8B5CF6]
      "
    >
      {isDark ? (
        <Sun className="h-4 w-4" />
      ) : (
        <Moon className="h-4 w-4" />
      )}
    </button>
  );
}