import { useQuery } from "@tanstack/react-query";

import { getProjection } from "@/api/projection";

import type {
  EmbeddingModel,
  ProjectionMethod,
} from "@/types";

export function useProjection(
  model: EmbeddingModel,
  method: ProjectionMethod,
  tsnePerplexity: number,
  umapNeighbors: number
) {
  return useQuery({
    queryKey: [
      "projection",
      model,
      method,
      tsnePerplexity,
      umapNeighbors,
    ],

    queryFn: () =>
      getProjection({
        model,
        method,
        perplexity: tsnePerplexity,
        n_neighbors: umapNeighbors,
      }),

    staleTime: 60_000,
  });
}