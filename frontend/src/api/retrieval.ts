import { apiClient } from "./client";
import type { EmbeddingModel, RetrievalResponse, SimilarityMetric } from "@/types";

export interface RetrieveParams {
  image: File;
  model: EmbeddingModel;
  metric: SimilarityMetric;
  topK: number;
}

/**
 * Uploads a query image and returns the top-K semantically similar images
 * from the FAISS index.
 *
 * TODO: confirm exact route + multipart field name — assumed POST
 * /retrieval/search with a multipart "image" field, matching the backend's
 * `retrieval` service module.
 */
export async function retrieveSimilarImages(params: RetrieveParams): Promise<RetrievalResponse> {
  const formData = new FormData();
  formData.append("image", params.image);
  formData.append("top_k", String(params.topK));

  const { data } = await apiClient.post(
    `/retrieve?model_id=${params.model}&top_k=${params.topK}`,
    formData,
    {
        headers: {
            "Content-Type": "multipart/form-data",
        },
    }
);
  return data;
}

/**
 * Retrieves the current backend/index status (used for the header's
 * online/offline indicator).
 *
 * TODO: confirm route — assumed GET /health.
 */
export async function getBackendHealth(): Promise<{ status: "ok" | "degraded" | "down" }> {
  const { data } = await apiClient.get<{ status: "ok" | "degraded" | "down" }>("/health");
  return data;
}
