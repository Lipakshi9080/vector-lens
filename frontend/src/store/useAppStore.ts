import { create } from "zustand";

import type {
  BackendStatus,
  EmbeddingModel,
  EmbeddingPoint,
  ProjectionMethod,
  RetrievalResponse,
  SimilarityMetric,
} from "@/types";

export type Theme = "light" | "dark";

interface AppState {
  // -- Upload & query --------------------------------------------------
  uploadedImage: File | null;
  uploadedImagePreviewUrl: string | null;
  setUploadedImage: (file: File | null) => void;

  // -- Control bar selections -----------------------------------------
  embeddingModel: EmbeddingModel;
  setEmbeddingModel: (model: EmbeddingModel) => void;

  projectionMethod: ProjectionMethod;
  setProjectionMethod: (method: ProjectionMethod) => void;

  similarityMetric: SimilarityMetric;
  setSimilarityMetric: (metric: SimilarityMetric) => void;

  topK: number;
  setTopK: (k: number) => void;

  // -- Projection parameters ------------------------------------------
  tsnePerplexity: number;
  setTsnePerplexity: (value: number) => void;

  umapNeighbors: number;
  setUmapNeighbors: (value: number) => void;

  // -- Retrieval results -----------------------------------------------
  retrievalResponse: RetrievalResponse | null;
  setRetrievalResponse: (
    response: RetrievalResponse | null
  ) => void;

  // -- Selection state -------------------------------------------------
  selectedPoint: EmbeddingPoint | null;
  setSelectedPoint: (
    point: EmbeddingPoint | null
  ) => void;

  selectedImage: string | null;
  setSelectedImage: (path: string | null) => void;

  selectedGalleryIndex: number;
  setSelectedGalleryIndex: (index: number) => void;

  // -- Theme -----------------------------------------------------------
  theme: Theme;
  toggleTheme: () => void;
  setTheme: (theme: Theme) => void;

  // -- Backend status --------------------------------------------------
  backendStatus: BackendStatus;
  setBackendStatus: (status: BackendStatus) => void;

  reset: () => void;
}

const prefersDark =
  typeof window !== "undefined" &&
  window
    .matchMedia?.("(prefers-color-scheme: dark)")
    .matches;

export const useAppStore = create<AppState>(
  (set, get) => ({
    // ---------------------------------------------------------------
    // Upload
    // ---------------------------------------------------------------

    uploadedImage: null,

    uploadedImagePreviewUrl: null,

    setUploadedImage: (file) => {
      const prev =
        get().uploadedImagePreviewUrl;

      if (prev) {
        URL.revokeObjectURL(prev);
      }

      set({
        uploadedImage: file,
        uploadedImagePreviewUrl: file
          ? URL.createObjectURL(file)
          : null,
      });
    },

    // ---------------------------------------------------------------
    // Embedding model
    // ---------------------------------------------------------------

    embeddingModel: "clip_vitb32",

    setEmbeddingModel: (model) =>
      set({
        embeddingModel: model,
      }),

    // ---------------------------------------------------------------
    // Projection method
    // ---------------------------------------------------------------

    projectionMethod: "pca",

    setProjectionMethod: (method) =>
      set({
        projectionMethod: method,
      }),

    // ---------------------------------------------------------------
    // Similarity metric
    // ---------------------------------------------------------------

    similarityMetric: "cosine",

    setSimilarityMetric: (metric) =>
      set({
        similarityMetric: metric,
      }),

    // ---------------------------------------------------------------
    // Top-K
    // ---------------------------------------------------------------

    topK: 10,

    setTopK: (k) =>
      set({
        topK: k,
      }),

    // ---------------------------------------------------------------
    // Projection parameters
    // ---------------------------------------------------------------

    // t-SNE default
    tsnePerplexity: 30,

    setTsnePerplexity: (value) =>
      set({
        tsnePerplexity: value,
      }),

    // UMAP default
    umapNeighbors: 15,

    setUmapNeighbors: (value) =>
      set({
        umapNeighbors: value,
      }),

    // ---------------------------------------------------------------
    // Retrieval
    // ---------------------------------------------------------------

    retrievalResponse: null,

    setRetrievalResponse: (response) =>
      set({
        retrievalResponse: response,
        selectedGalleryIndex: 0,
      }),

    // ---------------------------------------------------------------
    // Selection
    // ---------------------------------------------------------------

    selectedPoint: null,

    setSelectedPoint: (point) =>
      set({
        selectedPoint: point,
      }),

    selectedImage: null,

    setSelectedImage: (path) =>
      set({
        selectedImage: path,
      }),

    selectedGalleryIndex: 0,

    setSelectedGalleryIndex: (index) =>
      set({
        selectedGalleryIndex: index,
      }),

    // ---------------------------------------------------------------
    // Theme
    // ---------------------------------------------------------------

    theme: prefersDark ? "dark" : "light",

    toggleTheme: () =>
      set((s) => ({
        theme:
          s.theme === "dark"
            ? "light"
            : "dark",
      })),

    setTheme: (theme) =>
      set({
        theme,
      }),

    // ---------------------------------------------------------------
    // Backend status
    // ---------------------------------------------------------------

    backendStatus: "checking",

    setBackendStatus: (status) =>
      set({
        backendStatus: status,
      }),

    // ---------------------------------------------------------------
    // Reset
    // ---------------------------------------------------------------

    reset: () =>
      set({
        uploadedImage: null,
        uploadedImagePreviewUrl: null,
        retrievalResponse: null,
        selectedPoint: null,
        selectedImage: null,
        selectedGalleryIndex: 0,

        // Reset projection parameters
        tsnePerplexity: 30,
        umapNeighbors: 15,
      }),
  })
);