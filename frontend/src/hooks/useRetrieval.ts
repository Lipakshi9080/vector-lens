import { useMutation } from "@tanstack/react-query";
import { retrieveSimilarImages, type RetrieveParams } from "@/api/retrieval";
import { normalizeApiError } from "@/api/client";
import type { ApiErrorShape } from "@/types";
import { useAppStore } from "@/store/useAppStore";

export function useRetrieval() {
  const setRetrievalResponse = useAppStore((s) => s.setRetrievalResponse);

  return useMutation({
    mutationFn: async (params: RetrieveParams) => {
      try {
        return await retrieveSimilarImages(params);
      } catch (error) {
        throw normalizeApiError(error) as ApiErrorShape;
      }
    },
    onSuccess: (data) => {
      setRetrievalResponse(data);
    },
  });
}
