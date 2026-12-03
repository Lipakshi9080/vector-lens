import { API_BASE_URL } from "./client";

export function resolveImageUrl(
  imagePath?: string | null
): string {
  if (!imagePath) {
    return "";
  }

  if (/^https?:\/\//i.test(imagePath)) {
    return imagePath;
  }

  let cleanPath = imagePath
    .trim()
    .replace(/\\/g, "/")
    .replace(/^\/+/, "");

  const markers = [
    "data/images/",
    "images/",
  ];

  for (const marker of markers) {
    const index = cleanPath
      .toLowerCase()
      .indexOf(marker);

    if (index >= 0) {
      cleanPath = cleanPath.slice(
        index + marker.length
      );
      break;
    }
  }

  const encodedPath = cleanPath
    .split("/")
    .filter(Boolean)
    .map((segment) =>
      encodeURIComponent(segment)
    )
    .join("/");

  return `${API_BASE_URL}/images/${encodedPath}`;
}