import {
  useCallback,
  useMemo,
  useState,
} from "react";

import { motion } from "framer-motion";

import { Header } from "@/components/Header/Header";
import { ControlBar } from "@/components/ControlBar/ControlBar";
import { EmbeddingPlot } from "@/components/EmbeddingPlot/EmbeddingPlot";
import { RetrievalInspector } from "@/components/RetrievalInspector/RetrievalInspector";
import { Gallery } from "@/components/Gallery/Gallery";

import { useProjection } from "@/hooks/useProjection";
import { useBackendStatus } from "@/hooks/useBackendStatus";

import { useAppStore } from "@/store/useAppStore";
import { apiClient } from "@/api/client";

import type { EmbeddingPoint } from "@/types";

export function Dashboard() {
  useBackendStatus();

  const embeddingModel = useAppStore(
    (s) => s.embeddingModel
  );

  const projectionMethod = useAppStore(
    (s) => s.projectionMethod
  );

  const tsnePerplexity = useAppStore(
    (s) => s.tsnePerplexity
  );

  const umapNeighbors = useAppStore(
    (s) => s.umapNeighbors
  );

  const topK = useAppStore(
    (s) => s.topK
  );

  const selectedPoint = useAppStore(
    (s) => s.selectedPoint
  );

  const setSelectedPoint = useAppStore(
    (s) => s.setSelectedPoint
  );

  const setSelectedGalleryIndex =
    useAppStore(
      (s) => s.setSelectedGalleryIndex
    );

  const retrievalResponse = useAppStore(
    (s) => s.retrievalResponse
  );

  const setRetrievalResponse =
    useAppStore(
      (s) => s.setRetrievalResponse
    );

  /*
   * ---------------------------------------------------------
   * Prevent multiple point-click retrievals
   * at the same time.
   * ---------------------------------------------------------
   */
  const [
    isPointRetrieving,
    setIsPointRetrieving,
  ] = useState(false);

  /*
   * ---------------------------------------------------------
   * Load projection
   *
   * Changing:
   * - model
   * - projection method
   * - t-SNE perplexity
   * - UMAP neighbors
   *
   * causes a new projection request.
   * ---------------------------------------------------------
   */
  const projection = useProjection(
    embeddingModel,
    projectionMethod,
    tsnePerplexity,
    umapNeighbors
  );

  /*
   * ---------------------------------------------------------
   * Match retrieval results to projection points.
   * ---------------------------------------------------------
   */
  const topKPoints = useMemo<
    EmbeddingPoint[]
  >(() => {
    if (
      !retrievalResponse?.results?.length
    ) {
      return [];
    }

    if (
      !projection.data?.points?.length
    ) {
      return [];
    }

    const projectionPoints =
      projection.data.points;

    return retrievalResponse.results
      .map((result) => {
        let point =
          projectionPoints.find(
            (p) =>
              p.id === result.id
          );

        /*
         * Fallback matching by filename.
         */
        if (!point) {
          point =
            projectionPoints.find(
              (p) =>
                p.filename ===
                  result.filename ||
                p.id.endsWith(
                  `/${result.filename}`
                )
            );
        }

        if (!point) {
          return null;
        }

        return {
          ...point,
          similarity:
            result.similarity,
        };
      })
      .filter(
        (
          point
        ): point is NonNullable<
          typeof point
        > => point !== null
      );
  }, [
    retrievalResponse,
    projection.data?.points,
  ]);

  /*
   * ---------------------------------------------------------
   * Clicking a Top-K point:
   *
   * 1. Highlight clicked point.
   * 2. Send dataset path to backend.
   * 3. Run fresh retrieval.
   * 4. Update Top-K / Gallery / Inspector.
   * ---------------------------------------------------------
   */
  const handlePointClick =
    useCallback(
      async (
        point: EmbeddingPoint
      ) => {
        /*
         * Ignore additional clicks while
         * retrieval is running.
         */
        if (isPointRetrieving) {
          return;
        }

        setIsPointRetrieving(true);

        setSelectedPoint(point);

        console.log(
          "[Vector Lens] Embedding point selected:",
          {
            id: point.id,
            filename: point.filename,
            imagePath:
              point.imagePath,
          }
        );

        try {
          /*
           * The selected image already exists
           * inside the backend dataset.
           */
          const {
            data: responseData,
          } = await apiClient.post(
            "/retrieve-by-path",
            null,
            {
              params: {
                image_path: point.id,
                model_id:
                  embeddingModel,
                top_k: topK,
              },
            }
          );

          /*
           * Update Top-K,
           * Gallery and Inspector.
           */
          setRetrievalResponse(
            responseData
          );

          /*
           * Keep clicked point highlighted.
           */
          setSelectedPoint(point);

          /*
           * Start gallery from first result.
           */
          setSelectedGalleryIndex(0);

          console.log(
            "[Vector Lens] New retrieval completed:",
            {
              query: point.filename,
              results:
                responseData?.results
                  ?.length ?? 0,
            }
          );
        } catch (error) {
          console.error(
            "[Vector Lens] Failed to retrieve selected point:",
            error
          );
        } finally {
          setIsPointRetrieving(false);
        }
      },
      [
        embeddingModel,
        topK,
        isPointRetrieving,
        setSelectedGalleryIndex,
        setSelectedPoint,
        setRetrievalResponse,
      ]
    );

  return (
    <div
      className="
        min-h-screen
        overflow-x-hidden
        overflow-y-auto
        bg-canvas
      "
    >
      <Header />

      <ControlBar />

      <motion.main
        initial={{
          opacity: 0,
          y: 8,
        }}
        animate={{
          opacity: 1,
          y: 0,
        }}
        transition={{
          duration: 0.35,
          delay: 0.05,
        }}
        className="w-full"
      >
        {/* ============================================================
            TOP WORKSPACE
            Plot 50% + Retrieval Inspector 50%
            ============================================================ */}

        <div
          className="
            grid
            w-full
            grid-cols-1
            items-stretch
            border-2
            border-border
            lg:grid-cols-2
          "
        >
          {/* ==========================================================
              LEFT — EMBEDDING VISUALIZATION
              ========================================================== */}

          <section
            className="
              flex
              min-w-0
              items-center
              justify-center
              border-b-2
              border-border
              p-4
              sm:p-5
              lg:min-h-[calc(100vh-10rem)]
              lg:border-b-0
              lg:border-r-2
              lg:p-6
            "
          >
            <div
              className="
                h-[calc(100vh-12rem)]
                min-h-[600px]
                w-full
                overflow-hidden
              "
            >
              <EmbeddingPlot
                points={
                  projection.data?.points ??
                  []
                }

                topKPoints={
                  topKPoints
                }

                /*
                 * IMPORTANT:
                 * isFetching works for BOTH initial
                 * loading and parameter changes.
                 */
                isLoading={
                  projection.isFetching
                }

                /*
                 * IMPORTANT:
                 * Pass the active projection settings
                 * into EmbeddingPlot.
                 */
                projectionMethod={
                  projectionMethod
                }

                tsnePerplexity={
                  tsnePerplexity
                }

                umapNeighbors={
                  umapNeighbors
                }

                errorMessage={
                  projection.isError
                    ? "Couldn't load the embedding projection."
                    : null
                }

                onRetry={() =>
                  projection.refetch()
                }

                selectedPointId={
                  selectedPoint?.id ??
                  null
                }

                onPointClick={
                  handlePointClick
                }
              />
            </div>
          </section>

          {/* ==========================================================
              RIGHT — RETRIEVAL INSPECTOR
              ========================================================== */}

          <section
            className="
              min-w-0
              overflow-visible
              p-4
              sm:p-5
              lg:p-6
            "
          >
            <RetrievalInspector />
          </section>
        </div>

        {/* ============================================================
            FULL WIDTH — TOP-K GALLERY
            ============================================================ */}

        <section
          className="
            w-full
            border-t-2
            border-border
            p-4
            sm:p-5
            lg:p-6
          "
        >
          <div
            className="
              w-full
              min-w-0
            "
          >
            <Gallery />
          </div>
        </section>
      </motion.main>
    </div>
  );
}