import { apiClient } from "./client";
import { resolveImageUrl } from "./images";

import type {
  EmbeddingModel,
  ProjectionMethod,
  ProjectionResponse,
} from "@/types";

export interface GetProjectionParams {
  model: EmbeddingModel;
  method: ProjectionMethod;

  // t-SNE parameter
  perplexity?: number;

  // UMAP parameter
  n_neighbors?: number;
}

export async function getProjection(
  params: GetProjectionParams
): Promise<ProjectionResponse> {
  const { data } = await apiClient.get(
    "/projection",
    {
      params: {
        model_id: params.model,
        reducer: params.method,

        // Send t-SNE perplexity
        ...(params.method === "tsne" && {
          perplexity: params.perplexity,
        }),

        // Send UMAP number of neighbors
        ...(params.method === "umap" && {
          n_neighbors: params.n_neighbors,
        }),
      },
    }
  );

  const points = Array.isArray(data.points)
    ? data.points
    : [];

  return {
    model: data.model_id,
    method: data.reducer,

    points: points
      .map((p: any) => {
        const imageId = String(
          p.image_id ?? p.id ?? ""
        );

        if (!imageId) {
          return null;
        }

        const parts = imageId.split("/");

        const filename =
          parts.length > 1
            ? parts[parts.length - 1]
            : imageId;

        const category =
          parts.length > 1
            ? parts[0]
            : "unknown";

        return {
          id: imageId,

          x: Number(p.x),
          y: Number(p.y),

          category,
          filename,

          imagePath:
            resolveImageUrl(imageId),
        };
      })
      .filter(Boolean),
  };
}