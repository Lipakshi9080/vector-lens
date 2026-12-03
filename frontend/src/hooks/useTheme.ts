import { useEffect } from "react";
import { useAppStore } from "@/store/useAppStore";

const STORAGE_KEY = "vector-lens-theme";

export function useTheme() {
  const theme = useAppStore((s) => s.theme);
  const setTheme = useAppStore((s) => s.setTheme);

  // Restore persisted preference on mount.
  useEffect(() => {
    const saved = window.localStorage.getItem(STORAGE_KEY);

    if (saved === "light" || saved === "dark") {
      setTheme(saved);
    }

    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Apply theme to the document and persist it.
  useEffect(() => {
    const root = document.documentElement;

    root.classList.toggle("dark", theme === "dark");

    window.localStorage.setItem(
      STORAGE_KEY,
      theme
    );
  }, [theme]);

  const toggleTheme = () => {
    setTheme(theme === "dark" ? "light" : "dark");
  };

  return {
    theme,
    toggleTheme,
  };
}