import axios, { type AxiosError } from "axios";
import type { ApiErrorShape } from "@/types";

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ??
  "http://127.0.0.1:8000/api/v1";

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 20000,
  headers: {
    "Content-Type": "application/json",
  },
});

export function normalizeApiError(error: unknown): ApiErrorShape {
  if (axios.isAxiosError(error)) {
    const err = error as AxiosError<{
      detail?: string;
      message?: string;
    }>;

    return {
      message:
        err.response?.data?.detail ??
        err.response?.data?.message ??
        err.message ??
        "Something went wrong talking to the backend.",
      status: err.response?.status,
      code: err.code,
    };
  }

  if (error instanceof Error) {
    return {
      message: error.message,
    };
  }

  return {
    message: "Unknown error.",
  };
}