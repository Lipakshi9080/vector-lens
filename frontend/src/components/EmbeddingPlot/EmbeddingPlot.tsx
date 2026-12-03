import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import {
  Download,
  Maximize2,
  Minimize2,
  Radar,
  RotateCcw,
  ZoomIn,
  ZoomOut,
} from "lucide-react";

import { Button } from "@/components/ui/Button";
import { IconTooltip } from "@/components/ui/Tooltip";
import { EmptyState } from "@/components/ui/EmptyState";
import { LoadingOverlay } from "@/components/LoadingOverlay/LoadingOverlay";
import { ErrorCard } from "@/components/ErrorCard/ErrorCard";

import { categoryColor } from "@/utils/format";
import { cn } from "@/utils/cn";

import type { EmbeddingPoint } from "@/types";
import type { default as PlotComponent } from "react-plotly.js";
import type * as PlotlyJS from "plotly.js";

export interface EmbeddingPlotProps {
  points: EmbeddingPoint[];

  /*
   * Current projection configuration.
   */
  projectionMethod:
    | "pca"
    | "tsne"
    | "umap";

  tsnePerplexity: number;

  umapNeighbors: number;

  /*
   * Retrieval results.
   *
   * Only Top-K points are clickable.
   */
  topKPoints?: EmbeddingPoint[];

  isLoading?: boolean;

  errorMessage?: string | null;

  onRetry?: () => void;

  selectedPointId?: string | null;

  onPointClick?: (
    point: EmbeddingPoint
  ) => void;

  onSelectionChange?: (
    points: EmbeddingPoint[]
  ) => void;

  className?: string;
}

const ZOOM_FACTOR = 0.65;

export function EmbeddingPlot({
  points,
  topKPoints = [],
  isLoading,

  projectionMethod,
  tsnePerplexity,
  umapNeighbors,

  errorMessage,
  onRetry,
  selectedPointId,
  onPointClick,
  onSelectionChange,
  className,
}: EmbeddingPlotProps) {
  const [isFullscreen, setIsFullscreen] =
    useState(false);

  const [revision, setRevision] =
    useState(0);

  const [, setHoveredId] =
    useState<string | null>(null);

  const [plotModule, setPlotModule] =
    useState<{
      Plot: typeof PlotComponent;
      Plotly: typeof PlotlyJS;
    } | null>(null);

  const graphDivRef =
    useRef<any>(null);

  /*
   * ==========================================================
   * ACTIVE PROJECTION LABEL
   * ==========================================================
   *
   * This is what appears in the plot header.
   *
   * t-SNE:
   *     t-SNE · Perplexity 35
   *
   * UMAP:
   *     UMAP · Neighbors 30
   *
   * PCA:
   *     PCA
   */
  const projectionLabel = useMemo(() => {
    if (
      projectionMethod === "tsne"
    ) {
      return `t-SNE · Perplexity ${tsnePerplexity}`;
    }

    if (
      projectionMethod === "umap"
    ) {
      return `UMAP · Neighbors ${umapNeighbors}`;
    }

    return "PCA";
  }, [
    projectionMethod,
    tsnePerplexity,
    umapNeighbors,
  ]);

  /*
   * ==========================================================
   * LOAD PLOTLY
   * ==========================================================
   */
  useEffect(() => {
    let cancelled = false;

    import("./PlotlyPlot")
      .then((mod) => {
        if (cancelled) {
          return;
        }

        setPlotModule({
          Plot:
            mod.default as unknown as typeof PlotComponent,

          Plotly:
            mod.Plotly as unknown as typeof PlotlyJS,
        });
      })
      .catch((error) => {
        console.error(
          "[Vector Lens] Failed to load Plotly:",
          error
        );
      });

    return () => {
      cancelled = true;
    };
  }, []);

  /*
   * ==========================================================
   * POINT LOOKUP
   * ==========================================================
   */
  const pointsById = useMemo(
    () =>
      new Map(
        points.map((point) => [
          point.id,
          point,
        ])
      ),
    [points]
  );

  /*
   * ==========================================================
   * TOP-K IDS
   * ==========================================================
   */
  const topKIds = useMemo(
    () =>
      new Set(
        topKPoints.map(
          (point) => point.id
        )
      ),
    [topKPoints]
  );

  /*
   * ==========================================================
   * CATEGORIES
   * ==========================================================
   */
  const categories = useMemo(
    () =>
      Array.from(
        new Set(
          points.map(
            (point) => point.category
          )
        )
      ),
    [points]
  );

  /*
   * ==========================================================
   * BACKGROUND TRACES
   * ==========================================================
   */
  const backgroundTraces =
    useMemo(
      () =>
        categories.map(
          (category) => {
            const categoryPoints =
              points.filter(
                (point) =>
                  point.category ===
                  category
              );

            return {
              type:
                "scattergl" as const,

              mode:
                "markers" as const,

              name: category,

              x: categoryPoints.map(
                (point) => point.x
              ),

              y: categoryPoints.map(
                (point) => point.y
              ),

              customdata:
                categoryPoints.map(
                  (point) => point.id
                ),

              hovertext:
                categoryPoints.map(
                  (point) =>
                    `<b>${point.filename}</b>`
                ),

              hoverinfo:
                "text" as const,

              marker: {
                /*
                 * Normal points are deliberately
                 * small because the dataset contains
                 * ~30k images.
                 */
                size: categoryPoints.map(
                  (point) =>
                    point.id ===
                    selectedPointId
                      ? 8
                      : 4
                ),

                color:
                  categoryColor(
                    category
                  ),

                /*
                 * Keep the dataset subtle.
                 *
                 * Top-K gets more visibility.
                 */
                opacity:
                  categoryPoints.map(
                    (point) =>
                      topKIds.has(
                        point.id
                      )
                        ? 0.25
                        : point.id ===
                            selectedPointId
                          ? 0.9
                          : 0.18
                  ),

                line: {
                  width:
                    categoryPoints.map(
                      (point) =>
                        point.id ===
                        selectedPointId
                          ? 2
                          : 0
                    ),
                },
              },

              /*
               * No legend because the plot is
               * already visually dense.
               */
              showlegend: false,
            };
          }
        ),
      [
        points,
        categories,
        selectedPointId,
        topKIds,
      ]
    );

  /*
   * ==========================================================
   * TOP-K TRACE
   * ==========================================================
   */
  const topKTrace =
    useMemo(() => {
      if (
        topKPoints.length === 0
      ) {
        return null;
      }

      return {
        type:
          "scattergl" as const,

        mode:
          "markers" as const,

        name: "Retrieved",

        showlegend: false,

        x: topKPoints.map(
          (point) => point.x
        ),

        y: topKPoints.map(
          (point) => point.y
        ),

        customdata:
          topKPoints.map(
            (point) => point.id
          ),

        /*
         * Keep your existing Top-K hover.
         */
        hovertext:
          topKPoints.map(
            (point, index) =>
              `<b>#${index + 1} ${point.filename}</b><br/>` +
              `${point.category}<br/>` +
              `Click to inspect`
          ),

        hoverinfo:
          "text" as const,

        marker: {
          size:
            topKPoints.map(
              (point) =>
                point.id ===
                selectedPointId
                  ? 20
                  : 15
            ),

          color:
            topKPoints.map(
              (point) =>
                categoryColor(
                  point.category
                )
            ),

          opacity: 1,

          line: {
            width:
              topKPoints.map(
                (point) =>
                  point.id ===
                  selectedPointId
                    ? 4
                    : 2
              ),

            color: "white",
          },
        },
      };
    }, [
      topKPoints,
      selectedPointId,
    ]);

  /*
   * ==========================================================
   * SELECTED POINT HALO
   * ==========================================================
   */
  const selectionHaloTrace =
    useMemo(() => {
      if (!selectedPointId) {
        return null;
      }

      const point =
        pointsById.get(
          selectedPointId
        );

      if (!point) {
        return null;
      }

      return {
        type:
          "scattergl" as const,

        mode:
          "markers" as const,

        name: "Selected",

        showlegend: false,

        hoverinfo:
          "skip" as const,

        x: [point.x],

        y: [point.y],

        customdata: [
          point.id,
        ],

        marker: {
          /*
           * Larger halo makes the selected
           * image easy to identify.
           */
          size: 32,

          color:
            "rgba(0, 0, 0, 0)",

          line: {
            width: 2,

            color:
              "hsl(38, 85%, 60%)",
          },
        },
      };
    }, [
      selectedPointId,
      pointsById,
    ]);

  /*
   * ==========================================================
   * CLICK HANDLER
   * ==========================================================
   */
  const handleClick =
    useCallback(
      (
        event: Readonly<{
          points: ReadonlyArray<{
            customdata?: unknown;
            curveNumber?: number;
          }>;
        }>
      ) => {
        const clicked =
          event.points?.[0];

        if (!clicked) {
          return;
        }

        const customData =
          clicked.customdata;

        if (
          typeof customData !==
          "string"
        ) {
          return;
        }

        /*
         * IMPORTANT:
         *
         * Only Top-K points can trigger
         * a new retrieval.
         */
        if (
          !topKIds.has(
            customData
          )
        ) {
          return;
        }

        const point =
          pointsById.get(
            customData
          );

        if (!point) {
          return;
        }

        console.log(
          "[Vector Lens] Top-K point clicked:",
          {
            id: point.id,
            filename:
              point.filename,
            imagePath:
              point.imagePath,
          }
        );

        onPointClick?.(
          point
        );
      },
      [
        topKIds,
        pointsById,
        onPointClick,
      ]
    );

  /*
   * ==========================================================
   * HOVER HANDLER
   * ==========================================================
   */
  const handleHover =
    useCallback(
      (
        event: Readonly<{
          points: ReadonlyArray<{
            customdata?: unknown;
          }>;
        }>
      ) => {
        const point =
          event.points?.[0];

        if (!point) {
          return;
        }

        const customData =
          point.customdata;

        const id =
          typeof customData ===
          "string"
            ? customData
            : null;

        setHoveredId(id);

        if (
          graphDivRef.current
        ) {
          graphDivRef.current.style.cursor =
            id &&
            topKIds.has(id)
              ? "pointer"
              : "default";
        }
      },
      [topKIds]
    );

  /*
   * ==========================================================
   * UNHOVER
   * ==========================================================
   */
  const handleUnhover =
    useCallback(() => {
      setHoveredId(null);

      if (
        graphDivRef.current
      ) {
        graphDivRef.current.style.cursor =
          "default";
      }
    }, []);

  /*
   * ==========================================================
   * BOX / LASSO SELECTION
   * ==========================================================
   */
  const handleSelected =
    useCallback(
      (
        event:
          | Readonly<{
              points: ReadonlyArray<{
                customdata?: unknown;
              }>;
            }>
          | undefined
      ) => {
        if (
          !event ||
          !onSelectionChange
        ) {
          return;
        }

        const ids =
          new Set(
            event.points
              .map(
                (point) =>
                  point.customdata
              )
              .filter(
                (
                  value
                ): value is string =>
                  typeof value ===
                  "string"
              )
          );

        onSelectionChange(
          points.filter(
            (point) =>
              ids.has(
                point.id
              )
          )
        );
      },
      [
        points,
        onSelectionChange,
      ]
    );

  /*
   * ==========================================================
   * ZOOM
   * ==========================================================
   */
  const zoomBy =
    useCallback(
      (factor: number) => {
        const graphDiv =
          graphDivRef.current;

        const Plotly =
          plotModule?.Plotly;

        if (
          !graphDiv ||
          !Plotly ||
          points.length === 0
        ) {
          return;
        }

        const fullLayout =
          graphDiv._fullLayout;

        const xRange =
          fullLayout?.xaxis
            ?.range ?? [
            Math.min(
              ...points.map(
                (point) =>
                  point.x
              )
            ),
            Math.max(
              ...points.map(
                (point) =>
                  point.x
              )
            ),
          ];

        const yRange =
          fullLayout?.yaxis
            ?.range ?? [
            Math.min(
              ...points.map(
                (point) =>
                  point.y
              )
            ),
            Math.max(
              ...points.map(
                (point) =>
                  point.y
              )
            ),
          ];

        const xCenter =
          (xRange[0] +
            xRange[1]) /
          2;

        const yCenter =
          (yRange[0] +
            yRange[1]) /
          2;

        const xHalf =
          ((xRange[1] -
            xRange[0]) /
            2) *
          factor;

        const yHalf =
          ((yRange[1] -
            yRange[0]) /
            2) *
          factor;

        Plotly.relayout(
          graphDiv,
          {
            "xaxis.range": [
              xCenter - xHalf,
              xCenter + xHalf,
            ],

            "yaxis.range": [
              yCenter - yHalf,
              yCenter + yHalf,
            ],

            "xaxis.autorange":
              false,

            "yaxis.autorange":
              false,
          }
        );
      },
      [
        plotModule,
        points,
      ]
    );

  /*
   * ==========================================================
   * RESET VIEW
   * ==========================================================
   */
  const resetView =
    useCallback(() => {
      setRevision(
        (value) => value + 1
      );
    }, []);

  /*
   * ==========================================================
   * DOWNLOAD
   * ==========================================================
   */
  const downloadPlot =
    useCallback(() => {
      const graphDiv =
        graphDivRef.current;

      const Plotly =
        plotModule?.Plotly;

      if (
        !graphDiv ||
        !Plotly
      ) {
        return;
      }

      Plotly.downloadImage(
        graphDiv,
        {
          format: "png",

          filename:
            "vector-lens-embedding-plot",

          width: 1800,

          height: 1100,
        }
      );
    }, [plotModule]);

  /*
   * ==========================================================
   * FULLSCREEN
   * ==========================================================
   */
  const toggleFullscreen =
    useCallback(() => {
      setIsFullscreen(
        (value) => !value
      );

      window.setTimeout(() => {
        if (
          graphDivRef.current &&
          plotModule?.Plotly
        ) {
          plotModule.Plotly.Plots.resize(
            graphDivRef.current
          );
        }
      }, 100);
    }, [plotModule]);

  /*
   * ==========================================================
   * CONTROLS
   * ==========================================================
   */
  const controlsDisabled =
    !plotModule ||
    points.length === 0;

  /*
   * ==========================================================
   * RENDER
   * ==========================================================
   */
  return (
    <div
      className={cn(
        isFullscreen
          ? "fixed inset-4 z-[100] flex flex-col overflow-hidden rounded-card border border-border bg-panel shadow-2xl"
          : "relative flex h-full min-h-0 flex-col overflow-hidden rounded-card border border-border bg-panel",
        className
      )}
    >
      {/* ====================================================
          HEADER
          ==================================================== */}

      <div
        className="
          flex
          h-11
          shrink-0
          items-center
          justify-between
          border-b
          border-border
          px-3
        "
      >
        <div
          className="
            flex
            min-w-0
            items-center
            gap-2
          "
        >
          <span
            className="
              h-1.5
              w-1.5
              shrink-0
              rounded-full
              bg-accent-gold
            "
          />

          <h2
            className="
              truncate
              font-display
              text-sm
              font-semibold
              uppercase
              tracking-wider
              text-muted
            "
          >
            Embedding space
          </h2>

          {/* =================================================
              ACTIVE PROJECTION
              ================================================= */}

          <span
            className="
              ml-1
              hidden
              shrink-0
              rounded-md
              border
              border-border
              bg-canvas
              px-2
              py-1
              text-[10px]
              font-semibold
              text-muted
              sm:inline-flex
            "
          >
            {projectionLabel}
          </span>

          {topKPoints.length >
            0 && (
            <span
              className="
                ml-2
                shrink-0
                text-xs
                font-semibold
                text-accent-gold
              "
            >
              {topKPoints.length}{" "}
              retrieved
            </span>
          )}

          <span
            className="
              ml-2
              hidden
              text-xs
              text-muted
              sm:inline
            "
          >
            {points.length.toLocaleString()}{" "}
            points
          </span>
        </div>

        {/* ==================================================
            PLOT TOOLBAR
            ================================================== */}

        <div
          className="
            flex
            shrink-0
            items-center
            gap-0.5
          "
        >
          <IconTooltip label="Zoom in">
            <Button
              variant="ghost"
              size="icon"
              aria-label="Zoom in"
              disabled={
                controlsDisabled
              }
              onClick={() =>
                zoomBy(
                  ZOOM_FACTOR
                )
              }
            >
              <ZoomIn className="h-4 w-4" />
            </Button>
          </IconTooltip>

          <IconTooltip label="Zoom out">
            <Button
              variant="ghost"
              size="icon"
              aria-label="Zoom out"
              disabled={
                controlsDisabled
              }
              onClick={() =>
                zoomBy(
                  1 /
                    ZOOM_FACTOR
                )
              }
            >
              <ZoomOut className="h-4 w-4" />
            </Button>
          </IconTooltip>

          <IconTooltip label="Reset view">
            <Button
              variant="ghost"
              size="icon"
              aria-label="Reset view"
              onClick={
                resetView
              }
            >
              <RotateCcw className="h-4 w-4" />
            </Button>
          </IconTooltip>

          <IconTooltip label="Download plot">
            <Button
              variant="ghost"
              size="icon"
              aria-label="Download plot"
              disabled={
                controlsDisabled
              }
              onClick={
                downloadPlot
              }
            >
              <Download className="h-4 w-4" />
            </Button>
          </IconTooltip>

          <IconTooltip
            label={
              isFullscreen
                ? "Exit fullscreen"
                : "Expand plot"
            }
          >
            <Button
              variant="ghost"
              size="icon"
              aria-label={
                isFullscreen
                  ? "Exit fullscreen"
                  : "Expand plot"
              }
              onClick={
                toggleFullscreen
              }
            >
              {isFullscreen ? (
                <Minimize2 className="h-4 w-4" />
              ) : (
                <Maximize2 className="h-4 w-4" />
              )}
            </Button>
          </IconTooltip>
        </div>
      </div>

      {/* ====================================================
          PLOT AREA
          ==================================================== */}

      <div
        className="
          relative
          min-h-0
          flex-1
          overflow-hidden
          bg-star-grid
        "
      >
        {isLoading && (
          <LoadingOverlay
            label="Updating projection..."
          />
        )}

        {!isLoading &&
          errorMessage && (
            <div
              className="
                flex
                h-full
                items-center
                justify-center
                p-6
              "
            >
              <ErrorCard
                message={
                  errorMessage
                }
                onRetry={
                  onRetry
                }
              />
            </div>
          )}

        {!isLoading &&
          !errorMessage &&
          points.length === 0 && (
            <EmptyState
              icon={Radar}
              title="No embeddings to show yet"
              description="Upload an image and run a retrieval, or select a model/method above."
            />
          )}

        {!isLoading &&
          !errorMessage &&
          points.length > 0 &&
          !plotModule && (
            <LoadingOverlay
              label="Loading plot engine..."
            />
          )}

        {!isLoading &&
          !errorMessage &&
          points.length > 0 &&
          plotModule && (
            <plotModule.Plot
              data={[
                ...backgroundTraces,

                ...(topKTrace
                  ? [topKTrace]
                  : []),

                ...(selectionHaloTrace
                  ? [
                      selectionHaloTrace,
                    ]
                  : []),
              ] as any}
              layout={{
                autosize: true,

                margin: {
                  l: 8,
                  r: 8,
                  t: 4,
                  b: 8,
                },

                showlegend: false,

                dragmode: "pan",

                clickmode: "event",

                hovermode:
                  "closest",

                paper_bgcolor:
                  "transparent",

                plot_bgcolor:
                  "transparent",

                xaxis: {
                  showgrid: false,

                  zeroline: false,

                  showticklabels:
                    false,

                  ticks: "",

                  fixedrange:
                    false,

                  automargin:
                    false,
                },

                yaxis: {
                  showgrid: false,

                  zeroline: false,

                  showticklabels:
                    false,

                  ticks: "",

                  fixedrange:
                    false,

                  automargin:
                    false,
                },

                /*
                 * Coordinates are part of uirevision.
                 *
                 * When a new projection arrives,
                 * Plotly recognizes it as a new
                 * projection.
                 */
                uirevision:
                  `${points.length}-${points[0]?.x ?? 0}-${points[0]?.y ?? 0}`,
              }}
              config={{
                responsive: true,

                displaylogo: false,

                scrollZoom: true,

                displayModeBar: true,

                modeBarButtonsToRemove:
                  [
                    "lasso2d",
                    "select2d",
                    "autoScale2d",
                    "hoverClosestCartesian",
                    "hoverCompareCartesian",
                  ],
              }}
              revision={
                revision +
                topKPoints.length
              }
              onInitialized={(
                _figure,
                graphDiv
              ) => {
                graphDivRef.current =
                  graphDiv;

                graphDivRef.current.style.cursor =
                  "default";
              }}
              onUpdate={(
                _figure,
                graphDiv
              ) => {
                graphDivRef.current =
                  graphDiv;
              }}
              onClick={
                handleClick as any
              }
              onHover={
                handleHover as any
              }
              onUnhover={
                handleUnhover
              }
              onSelected={
                handleSelected as any
              }
              style={{
                width: "100%",
                height: "100%",
              }}
              useResizeHandler
            />
          )}
      </div>

      {/* ====================================================
          FULLSCREEN BACKDROP
          ==================================================== */}

      {isFullscreen && (
        <button
          type="button"
          aria-label="Close fullscreen plot"
          className="
            absolute
            inset-0
            -z-10
            cursor-default
          "
          onClick={() =>
            setIsFullscreen(
              false
            )
          }
        />
      )}
    </div>
  );
}