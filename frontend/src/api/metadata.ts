import { apiClient } from "./client";
import type { MetadataEntry } from "@/types";

/**
 * Fetches metadata for a single image by id — used when the EmbeddingPlot
 * emits a click and the Retrieval Inspector needs full details for a point
 * that didn't already carry them.
 *
 * TODO: confirm route — assumed GET /metadata/:id, matching the backend's
 * `storage` module's per-image metadata records.
 */
export async function getImageMetadata(id: string): Promise<MetadataEntry> {
  const { data } = await apiClient.get<MetadataEntry>(`/metadata/${id}`);
  return data;
}

/**
 * Fetches the list of available categories, e.g. to populate a filter
 * control. TODO: confirm route — assumed GET /metadata/categories.
 */
export async function getCategories(): Promise<string[]> {
  const { data } = await apiClient.get<string[]>("/metadata/categories");
  return data;
}
