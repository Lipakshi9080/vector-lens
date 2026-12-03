import { motion } from "framer-motion";
import { ImageOff, LayoutGrid } from "lucide-react";
import { resolveImageUrl } from "@/api/images";
import { formatSimilarity } from "@/utils/format";
import { useAppStore } from "@/store/useAppStore";
import { cn } from "@/utils/cn";
import { EmptyState } from "@/components/ui/EmptyState";
import type { RetrievalResult } from "@/types";

function GalleryCard({
  result,
  isActive,
  onClick,
}: {
  result: RetrievalResult;
  isActive: boolean;
  onClick: () => void;
}) {
  return (
    <motion.button
      type="button"
      onClick={onClick}
      whileHover={{ y: -2 }}
      className={cn(
        "group relative flex w-40 shrink-0 flex-col overflow-hidden rounded-card border bg-panel text-left transition-colors",
        isActive ? "border-[#A78BFA] shadow-glow" : "border-border hover:border-muted"
      )}
    >
      <div className="aspect-square w-full overflow-hidden bg-panel-raised">
        <img
          src={resolveImageUrl(result.imagePath)}
          alt={result.filename}
          className="h-full w-full object-cover transition-transform duration-300 group-hover:scale-105"
          loading="lazy"
        />
        <span className="absolute left-2 top-2 rounded-full bg-canvas/80 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-ink backdrop-blur mono-tabular">
          #{result.rank}
        </span>
      </div>
      <div className="flex flex-col gap-0.5 p-2">
        <span className="truncate text-xs font-medium text-ink">{result.category}</span>
        <span className="font-mono text-[11px] text-[#A78BFA] mono-tabular">
          {formatSimilarity(result.similarity)}
        </span>
      </div>
    </motion.button>
  );
}

export function Gallery() {
  const retrievalResponse = useAppStore((s) => s.retrievalResponse);
  const selectedGalleryIndex = useAppStore((s) => s.selectedGalleryIndex);
  const setSelectedGalleryIndex = useAppStore((s) => s.setSelectedGalleryIndex);

  return (
    <div className="flex h-full flex-col border-t border-border bg-panel">
      <div className="flex items-center gap-2 border-b border-border px-4 py-2.5 sm:px-6">
        <LayoutGrid className="h-3.5 w-3.5 text-muted" />
        <h2 className="font-display text-xs font-semibold uppercase tracking-wider text-muted">
          Top-K gallery
        </h2>
        {retrievalResponse && (
          <span className="font-mono text-[11px] text-muted mono-tabular">
            {retrievalResponse.results.length} results
          </span>
        )}
      </div>

      <div className="flex-1 overflow-x-auto px-4 py-3 sm:px-6">
        {!retrievalResponse || retrievalResponse.results.length === 0 ? (
          <EmptyState icon={ImageOff} title="Results will appear here after you run a retrieval." />
        ) : (
          <div className="flex gap-3">
            {retrievalResponse.results.map((result, index) => (
              <GalleryCard
                key={result.id}
                result={result}
                isActive={index === selectedGalleryIndex}
                onClick={() => setSelectedGalleryIndex(index)}
              />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
