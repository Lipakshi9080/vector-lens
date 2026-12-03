import {
  AnimatePresence,
  motion,
} from "framer-motion";
import {
  ChevronLeft,
  ChevronRight,
  Hash,
  Target,
} from "lucide-react";

import {
  Card,
  CardContent,
  CardHeader,
  CardTitle,
} from "@/components/ui/Card";
import { Button } from "@/components/ui/Button";
import { EmptyState } from "@/components/ui/EmptyState";
import { MetricCard } from "@/components/MetricCard/MetricCard";
import { ErrorCard } from "@/components/ErrorCard/ErrorCard";
import { resolveImageUrl } from "@/api/images";
import { formatSimilarity } from "@/utils/format";
import { useAppStore } from "@/store/useAppStore";

export function RetrievalInspector() {
  const retrievalResponse = useAppStore(
    (s) => s.retrievalResponse
  );

  const uploadedImagePreviewUrl = useAppStore(
    (s) => s.uploadedImagePreviewUrl
  );

  const selectedGalleryIndex = useAppStore(
    (s) => s.selectedGalleryIndex
  );

  const setSelectedGalleryIndex = useAppStore(
    (s) => s.setSelectedGalleryIndex
  );

  /*
   * ---------------------------------------------------------
   * No retrieval yet
   * ---------------------------------------------------------
   */
  if (!retrievalResponse) {
    return (
      <Card className="h-full">
        <EmptyState
          icon={Target}
          title="Nothing to inspect yet"
          description="Upload a query image and click Retrieve to inspect the results."
        />
      </Card>
    );
  }

  /*
   * ---------------------------------------------------------
   * No results
   * ---------------------------------------------------------
   */
  if (
    !retrievalResponse.results ||
    retrievalResponse.results.length === 0
  ) {
    return (
      <div className="flex h-full items-center justify-center p-6">
        <ErrorCard message="The query returned zero results." />
      </div>
    );
  }

  /*
   * ---------------------------------------------------------
   * Current retrieved result
   * ---------------------------------------------------------
   */
  const total = retrievalResponse.results.length;

  const current =
    retrievalResponse.results[selectedGalleryIndex] ??
    retrievalResponse.results[0];

  /*
   * ---------------------------------------------------------
   * Retrieved image
   *
   * This changes when the selected result changes.
   * ---------------------------------------------------------
   */
  const retrievedImageUrl =
    current.imagePath
      ? resolveImageUrl(current.imagePath)
      : "";

  /*
   * ---------------------------------------------------------
   * Query image
   *
   * IMPORTANT:
   * Always use the original uploaded image preview.
   *
   * Do NOT use:
   * retrievalResponse.queryImagePath
   *
   * This keeps the Query image fixed when a point is clicked.
   * ---------------------------------------------------------
   */
  const queryImageUrl = uploadedImagePreviewUrl;

  /*
   * ---------------------------------------------------------
   * Navigation
   * ---------------------------------------------------------
   */
  function goTo(delta: number) {
    const nextIndex =
      ((selectedGalleryIndex + delta) % total + total) %
      total;

    setSelectedGalleryIndex(nextIndex);
  }

  return (
    <Card className="flex h-full flex-col overflow-hidden">
      {/* =====================================================
          HEADER
      ===================================================== */}
      <CardHeader className="flex shrink-0 flex-row items-center justify-between border-b border-border py-4">
        <CardTitle className="text-lg">
          Retrieval inspector
        </CardTitle>

        <span className="font-mono text-sm text-muted mono-tabular">
          {selectedGalleryIndex + 1} / {total}
        </span>
      </CardHeader>

      {/* =====================================================
          CONTENT
      ===================================================== */}
      <CardContent className="flex flex-1 flex-col gap-4 overflow-y-auto pt-5">
        {/* ===================================================
            QUERY + RETRIEVED
        =================================================== */}
        <div className="grid grid-cols-2 gap-4">
          {/* -------------------------------------------------
              QUERY IMAGE
          ------------------------------------------------- */}
          <div className="flex min-w-0 flex-col gap-2">
            <div className="flex items-center justify-between">
              <span className="text-sm font-semibold uppercase tracking-wider text-muted">
                Query
              </span>

              <span className="text-sm font-semibold text-accent-teal">
                Input
              </span>
            </div>

            <div className="aspect-square overflow-hidden rounded-md border border-accent-teal/40 bg-panel-raised">
              {queryImageUrl ? (
                <img
                  src={queryImageUrl}
                  alt="Uploaded query image"
                  className="h-full w-full object-cover"
                  loading="eager"
                />
              ) : (
                <div className="flex h-full items-center justify-center p-3 text-center text-sm text-muted">
                  Query image unavailable
                </div>
              )}
            </div>

            <span
              className="truncate font-mono text-base font-medium text-ink"
              title="Uploaded image"
            >
              Uploaded image
            </span>
          </div>

          {/* -------------------------------------------------
              RETRIEVED IMAGE
          ------------------------------------------------- */}
          <div className="flex min-w-0 flex-col gap-2">
            <div className="flex items-center justify-between">
              <span className="text-sm font-semibold uppercase tracking-wider text-muted">
                Retrieved
              </span>

              <span className="font-mono text-sm font-semibold text-[#A78BFA]">
                #{current.rank}
              </span>
            </div>

            <AnimatePresence mode="wait">
              <motion.div
                key={current.id}
                initial={{
                  opacity: 0,
                  scale: 0.97,
                }}
                animate={{
                  opacity: 1,
                  scale: 1,
                }}
                exit={{
                  opacity: 0,
                  scale: 0.97,
                }}
                transition={{
                  duration: 0.18,
                }}
                className="aspect-square overflow-hidden rounded-md border-[#A78BFA]/40 bg-panel-raised shadow-glow"
              >
                {retrievedImageUrl ? (
                  <img
                    src={retrievedImageUrl}
                    alt={current.filename}
                    className="h-full w-full object-cover"
                    loading="eager"
                    onError={(event) => {
                      console.error(
                        "[Vector Lens] Failed to load retrieved image:",
                        retrievedImageUrl
                      );

                      event.currentTarget.style.display =
                        "none";
                    }}
                  />
                ) : (
                  <div className="flex h-full items-center justify-center p-3 text-center text-sm text-muted">
                    Retrieved image unavailable
                  </div>
                )}
              </motion.div>
            </AnimatePresence>

            <span
              className="truncate font-mono text-base font-medium text-ink"
              title={current.filename}
            >
              {current.filename}
            </span>
          </div>
        </div>

        {/* ===================================================
            METRICS
        =================================================== */}
        <div className="grid grid-cols-2 gap-3">
          <MetricCard
            label="Similarity"
            value={formatSimilarity(
              current.similarity
            )}
            icon={Target}
            accent
          />

          <MetricCard
            label="Rank"
            value={`#${current.rank}`}
            icon={Hash}
          />
        </div>
      </CardContent>

      {/* =====================================================
          NAVIGATION
      ===================================================== */}
      <div className="flex shrink-0 items-center justify-between border-t border-border px-4 py-4">
        <Button
          variant="primary"
          size="sm"
          onClick={() => goTo(-1)}
          disabled={total <= 1}
          className="text-sm"
        >
          <ChevronLeft className="h-4 w-4" />
          Previous
        </Button>

        <span className="font-mono text-xs text-muted">
          Result {selectedGalleryIndex + 1} of {total}
        </span>

        <Button
          variant="primary"
          size="sm"
          onClick={() => goTo(1)}
          disabled={total <= 1}
          className="text-sm"
        >
          Next
          <ChevronRight className="h-4 w-4" />
        </Button>
      </div>
    </Card>
  );
}