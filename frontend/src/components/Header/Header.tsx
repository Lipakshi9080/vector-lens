import { motion } from "framer-motion";
import { ThemeToggle } from "@/components/ThemeToggle/ThemeToggle";
import { useAppStore } from "@/store/useAppStore";
import { cn } from "@/utils/cn";

const STATUS_META = {
  online: {
    label: "Backend online",
    dot: "bg-success",
  },
  offline: {
    label: "Backend offline",
    dot: "bg-danger",
  },
  checking: {
    label: "Checking backend…",
    dot: "bg-warning",
  },
} as const;

function BackendStatusIndicator() {
  const status = useAppStore((s) => s.backendStatus);
  const meta = STATUS_META[status];

  return (
    <div className="flex items-center gap-2 rounded-full border border-border bg-panel-raised px-3 py-1.5 text-xs text-muted">
      <span className="relative flex h-2 w-2">
        <span
          className={cn(
            "absolute inline-flex h-full w-full rounded-full opacity-75",
            meta.dot,
            status === "checking" && "animate-ping"
          )}
        />

        <span
          className={cn(
            "relative inline-flex h-2 w-2 rounded-full",
            meta.dot
          )}
        />
      </span>

      <span className="hidden sm:inline">
        {meta.label}
      </span>
    </div>
  );
}

/* Vector Lens — Vector Space Logo */
function VectorLensLogo() {
  return (
    <div className="relative flex h-10 w-10 items-center justify-center">
      <svg
        viewBox="0 0 48 48"
        className="h-10 w-10"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        aria-label="Vector Lens logo"
        role="img"
      >
        {/* Lens glow */}
        <defs>
          <linearGradient
            id="vectorLensGradient"
            x1="8"
            y1="8"
            x2="40"
            y2="40"
            gradientUnits="userSpaceOnUse"
          >
            <stop offset="0" stopColor="#60A5FA" />
            <stop offset="0.5" stopColor="#8B5CF6" />
            <stop offset="1" stopColor="#6366F1" />
          </linearGradient>

          <filter
            id="vectorLensGlow"
            x="-50%"
            y="-50%"
            width="200%"
            height="200%"
          >
            <feGaussianBlur
              stdDeviation="1.5"
              result="blur"
            />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        {/* Lens circle */}
        <circle
          cx="21"
          cy="21"
          r="14.5"
          stroke="url(#vectorLensGradient)"
          strokeWidth="3"
          filter="url(#vectorLensGlow)"
        />

        {/* Lens handle */}
        <path
          d="M31.5 31.5L41 41"
          stroke="url(#vectorLensGradient)"
          strokeWidth="4"
          strokeLinecap="round"
        />

        {/* Vector connections */}
        <path
          d="M14 20L20 14L27 19L24 27L17 29L14 20Z"
          stroke="rgba(139,92,246,0.65)"
          strokeWidth="1.2"
        />

        <path
          d="M20 14L24 27"
          stroke="rgba(96,165,250,0.65)"
          strokeWidth="1.1"
        />

        <path
          d="M27 19L17 29"
          stroke="rgba(96,165,250,0.5)"
          strokeWidth="1.1"
        />

        {/* Embedding points */}
        <circle
          cx="14"
          cy="20"
          r="2.4"
          fill="#60A5FA"
        />

        <circle
          cx="20"
          cy="14"
          r="2.8"
          fill="#A78BFA"
        />

        <circle
          cx="27"
          cy="19"
          r="2.5"
          fill="#38BDF8"
        />

        <circle
          cx="24"
          cy="27"
          r="2.6"
          fill="#8B5CF6"
        />

        <circle
          cx="17"
          cy="29"
          r="2.2"
          fill="#60A5FA"
        />

        {/* Small vector points outside lens */}
        <circle
          cx="8"
          cy="10"
          r="1.2"
          fill="#8B5CF6"
        />

        <circle
          cx="11"
          cy="34"
          r="1"
          fill="#60A5FA"
        />

        <circle
          cx="34"
          cy="10"
          r="1"
          fill="#A78BFA"
        />
      </svg>
    </div>
  );
}

export function Header() {
  return (
    <header className="sticky top-0 z-40 flex h-16 items-center justify-between border-b border-border bg-canvas/85 px-4 backdrop-blur-md sm:px-6">
      <motion.div
        initial={{
          opacity: 0,
          x: -6,
        }}
        animate={{
          opacity: 1,
          x: 0,
        }}
        transition={{
          duration: 0.3,
        }}
        className="flex items-center gap-3"
      >
        {/* Vector Space Logo */}
        <VectorLensLogo />

        {/* Brand */}
        <div className="leading-tight">
          <h1 className="font-display text-[16px] font-semibold tracking-tight text-ink">
            Vector Lens
          </h1>

          <p className="hidden text-[11px] text-muted md:block">
            Interactive Embedding Visualization &amp; Semantic Retrieval Platform
          </p>
        </div>
      </motion.div>

      {/* Header Actions */}
      <div className="flex items-center gap-2 sm:gap-3">
        <BackendStatusIndicator />
        <ThemeToggle />
      </div>
    </header>
  );
}