import { useEffect } from "react";
import { useQuery } from "@tanstack/react-query";
import { getBackendHealth } from "@/api/retrieval";
import { useAppStore } from "@/store/useAppStore";

export function useBackendStatus() {
  const setBackendStatus = useAppStore((s) => s.setBackendStatus);

  const query = useQuery({
    queryKey: ["backend-health"],
    queryFn: getBackendHealth,
    refetchInterval: 15_000,
    retry: false,
  });

  useEffect(() => {
    if (query.status === "pending") {
      setBackendStatus("checking");
      return;
    }

    if (query.status === "error") {
      setBackendStatus("offline");
      return;
    }

    if (query.status === "success") {
      setBackendStatus(
        query.data?.status === "ok" ? "online" : "offline"
      );
    }
  }, [
    query.status,
    query.data,
    setBackendStatus,
  ]);

  return query;
}