// ============================================================================
// Vector Lens — core domain types
// These mirror the FastAPI backend's response shapes. Where the exact
// backend contract isn't confirmed yet, fields are marked optional and a
// TODO points to the API layer that should be tightened once the endpoint
// is verified.
// ============================================================================

export type EmbeddingModel =
  | "clip_vitb32"
  | "clip_vitb16";

export type ProjectionMethod = "pca" | "tsne" | "umap";

export type SimilarityMetric = "cosine" | "euclidean" | "dot";

export type BackendStatus = "online" | "offline" | "checking";

/** A single point in the reduced embedding space, ready to plot. */
export interface EmbeddingPoint {
  id: string;
  x: number;
  y: number;

  category: string;
  filename: string;
  imagePath: string;

  similarity?: number;
}

export interface ProjectionResponse {
  method: ProjectionMethod;
  model: EmbeddingModel;
  points: EmbeddingPoint[];
}

export interface RetrievalResult {
  id: string;
  rank: number;
  filename: string;
  imagePath: string;
  category: string;
  similarity: number;
  embeddingModel: EmbeddingModel;
}

export interface RetrievalResponse {
  queryImagePath: string;
  queryFilename?: string;
  model: EmbeddingModel;
  metric: SimilarityMetric;
  topK: number;
  results: RetrievalResult[];
}

export interface MetadataEntry {
  id: string;
  filename: string;
  imagePath: string;
  category: string;
  width?: number;
  height?: number;
}

export interface ApiErrorShape {
  message: string;
  code?: string;
  status?: number;
}
