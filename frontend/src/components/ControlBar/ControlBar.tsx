import { useRef, useState } from "react";

import {
  Download,
  ImageUp,
  Search,
  X,
} from "lucide-react";

import { Button } from "@/components/ui/Button";

import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/Select";

import { useAppStore } from "@/store/useAppStore";
import { useRetrieval } from "@/hooks/useRetrieval";
import { cn } from "@/utils/cn";

import type {
  EmbeddingModel,
  ProjectionMethod,
  SimilarityMetric,
} from "@/types";

const MODEL_OPTIONS: {
  value: EmbeddingModel;
  label: string;
}[] = [
  {
    value: "clip_vitb32",
    label: "CLIP ViT-B/32",
  },
  {
    value: "clip_vitb16",
    label: "CLIP ViT-B/16",
  },
];

const METHOD_OPTIONS: {
  value: ProjectionMethod;
  label: string;
}[] = [
  {
    value: "pca",
    label: "PCA",
  },
  {
    value: "tsne",
    label: "t-SNE",
  },
  {
    value: "umap",
    label: "UMAP",
  },
];

const METRIC_OPTIONS: {
  value: SimilarityMetric;
  label: string;
}[] = [
  {
    value: "cosine",
    label: "Cosine",
  },
  {
    value: "euclidean",
    label: "Euclidean",
  },
  {
    value: "dot",
    label: "Dot product",
  },
];

const TOPK_OPTIONS = [
  5,
  10,
  20,
  50,
];

const TSNE_PERPLEXITY_OPTIONS = [
  5,
  10,
  15,
  20,
  30,
  40,
  50,
];

const UMAP_NEIGHBOR_OPTIONS = [
  5,
  10,
  15,
  20,
  30,
  50,
];

function FieldLabel({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <span className="mb-1 block text-xs font-semibold uppercase tracking-wider text-muted">
      {children}
    </span>
  );
}

export function ControlBar() {
  const fileInputRef =
    useRef<HTMLInputElement>(null);

  const [isDragActive, setIsDragActive] =
    useState(false);

  const uploadedImage =
    useAppStore(
      (s) => s.uploadedImage
    );

  const uploadedImagePreviewUrl =
    useAppStore(
      (s) => s.uploadedImagePreviewUrl
    );

  const setUploadedImage =
    useAppStore(
      (s) => s.setUploadedImage
    );

  const embeddingModel =
    useAppStore(
      (s) => s.embeddingModel
    );

  const setEmbeddingModel =
    useAppStore(
      (s) => s.setEmbeddingModel
    );

  const projectionMethod =
    useAppStore(
      (s) => s.projectionMethod
    );

  const setProjectionMethod =
    useAppStore(
      (s) => s.setProjectionMethod
    );

  const tsnePerplexity =
    useAppStore(
      (s) => s.tsnePerplexity
    );

  const setTsnePerplexity =
    useAppStore(
      (s) => s.setTsnePerplexity
    );

  const umapNeighbors =
    useAppStore(
      (s) => s.umapNeighbors
    );

  const setUmapNeighbors =
    useAppStore(
      (s) => s.setUmapNeighbors
    );

  const similarityMetric =
    useAppStore(
      (s) => s.similarityMetric
    );

  const setSimilarityMetric =
    useAppStore(
      (s) => s.setSimilarityMetric
    );

  const topK =
    useAppStore(
      (s) => s.topK
    );

  const setTopK =
    useAppStore(
      (s) => s.setTopK
    );

  const retrievalResponse =
    useAppStore(
      (s) => s.retrievalResponse
    );

  const retrieval =
    useRetrieval();

  function handleFileSelect(
    e: React.ChangeEvent<HTMLInputElement>
  ) {
    const file =
      e.target.files?.[0] ?? null;

    setUploadedImage(file);
  }

  function handleDrop(
    e: React.DragEvent<HTMLDivElement>
  ) {
    e.preventDefault();

    setIsDragActive(false);

    const file =
      e.dataTransfer.files?.[0];

    if (
      file &&
      file.type.startsWith("image/")
    ) {
      setUploadedImage(file);
    }
  }

  function handleRetrieve() {
    if (!uploadedImage) {
      return;
    }

    retrieval.mutate({
      image: uploadedImage,
      model: embeddingModel,
      metric: similarityMetric,
      topK,
    });
  }

  function handleExport() {
    if (!retrievalResponse) {
      return;
    }

    const blob = new Blob(
      [
        JSON.stringify(
          retrievalResponse,
          null,
          2
        ),
      ],
      {
        type: "application/json",
      }
    );

    const url =
      URL.createObjectURL(blob);

    const a =
      document.createElement("a");

    a.href = url;

    a.download =
      "vector-lens-retrieval.json";

    a.click();

    URL.revokeObjectURL(url);
  }

  return (
    <div className="flex flex-wrap items-end gap-3 border-b-2 border-border bg-panel px-4 py-3 sm:px-6">

      {/* =====================================================
          QUERY IMAGE
          ===================================================== */}

      <div className="flex flex-col">
        <FieldLabel>
          Query image
        </FieldLabel>

        <input
          ref={fileInputRef}
          type="file"
          accept="image/*"
          className="hidden"
          onChange={handleFileSelect}
        />

        {uploadedImage ? (
          <div className="flex h-9 items-center gap-2 rounded-md border border-border bg-panel-raised pl-1 pr-2">

            <img
              src={
                uploadedImagePreviewUrl ??
                undefined
              }
              alt="Query preview"
              className="h-7 w-7 rounded object-cover"
            />

            <span className="max-w-[8rem] truncate text-sm text-ink">
              {uploadedImage.name}
            </span>

            <button
              type="button"
              aria-label="Remove uploaded image"
              onClick={() =>
                setUploadedImage(null)
              }
              className="text-muted hover:text-danger"
            >
              <X className="h-4 w-4" />
            </button>

          </div>
        ) : (
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragActive(true);
            }}
            onDragLeave={() =>
              setIsDragActive(false)
            }
            onDrop={handleDrop}
            onClick={() =>
              fileInputRef.current?.click()
            }
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (
                e.key === "Enter" ||
                e.key === " "
              ) {
                fileInputRef.current?.click();
              }
            }}
            className={cn(
              "flex h-9 cursor-pointer items-center gap-2 rounded-md border border-dashed px-3 text-sm transition-colors",

              isDragActive
                ? "border-accent-gold bg-accent-gold/10 text-accent-gold"
                : "border-border text-muted hover:border-muted hover:text-ink"
            )}
          >
            <ImageUp className="h-4 w-4" />

            {isDragActive
              ? "Drop to upload"
              : "Upload or drag an image"}
          </div>
        )}
      </div>

      {/* =====================================================
          EMBEDDING MODEL
          ===================================================== */}

      <div className="flex flex-col">
        <FieldLabel>
          Embedding model
        </FieldLabel>

        <Select
          value={embeddingModel}
          onValueChange={(v) =>
            setEmbeddingModel(
              v as EmbeddingModel
            )
          }
        >
          <SelectTrigger className="w-[9.5rem] text-sm">
            <SelectValue />
          </SelectTrigger>

          <SelectContent>
            {MODEL_OPTIONS.map(
              (opt) => (
                <SelectItem
                  key={opt.value}
                  value={opt.value}
                >
                  {opt.label}
                </SelectItem>
              )
            )}
          </SelectContent>
        </Select>
      </div>

      {/* =====================================================
          VISUALIZATION
          ===================================================== */}

      <div className="flex flex-col">
        <FieldLabel>
          Visualization
        </FieldLabel>

        <Select
          value={projectionMethod}
          onValueChange={(v) =>
            setProjectionMethod(
              v as ProjectionMethod
            )
          }
        >
          <SelectTrigger className="w-[9.5rem] text-sm">
            <SelectValue />
          </SelectTrigger>

          <SelectContent>
            {METHOD_OPTIONS.map(
              (opt) => (
                <SelectItem
                  key={opt.value}
                  value={opt.value}
                >
                  {opt.label}
                </SelectItem>
              )
            )}
          </SelectContent>
        </Select>
      </div>

      {/* =====================================================
          t-SNE PERPLEXITY
          ===================================================== */}

      {projectionMethod === "tsne" && (
        <div className="flex min-w-[10rem] flex-col">

          <div className="mb-1 flex items-center justify-between">

            <FieldLabel>
              Perplexity
            </FieldLabel>

            <span className="font-mono text-sm font-semibold text-accent-gold">
              {tsnePerplexity}
            </span>

          </div>

          <input
            type="range"
            min={5}
            max={50}
            step={5}
            value={tsnePerplexity}
            onChange={(e) =>
              setTsnePerplexity(
                Number(e.target.value)
              )
            }
            className="
              h-1.5
              w-full
              cursor-pointer
              appearance-none
              rounded-full
              bg-border
              accent-accent-gold
            "
            aria-label="t-SNE perplexity"
          />

          <div className="mt-1 flex justify-between text-[10px] text-muted">
            <span>5</span>
            <span>50</span>
          </div>

        </div>
      )}

      {/* =====================================================
          UMAP NEIGHBORS
          ===================================================== */}

      {projectionMethod === "umap" && (
        <div className="flex min-w-[10rem] flex-col">

          <div className="mb-1 flex items-center justify-between">

            <FieldLabel>
              Neighbors
            </FieldLabel>

            <span className="font-mono text-sm font-semibold text-accent-gold">
              {umapNeighbors}
            </span>

          </div>

          <input
            type="range"
            min={5}
            max={50}
            step={5}
            value={umapNeighbors}
            onChange={(e) =>
              setUmapNeighbors(
                Number(e.target.value)
              )
            }
            className="
              h-1.5
              w-full
              cursor-pointer
              appearance-none
              rounded-full
              bg-border
              accent-accent-gold
            "
            aria-label="UMAP neighbors"
          />

          <div className="mt-1 flex justify-between text-[10px] text-muted">
            <span>5</span>
            <span>50</span>
          </div>

        </div>
      )}

      {/* =====================================================
          TOP-K
          ===================================================== */}

      <div className="flex flex-col">
        <FieldLabel>
          Top-K
        </FieldLabel>

        <Select
          value={String(topK)}
          onValueChange={(v) =>
            setTopK(Number(v))
          }
        >
          <SelectTrigger className="w-[6rem] text-sm">
            <SelectValue />
          </SelectTrigger>

          <SelectContent>
            {TOPK_OPTIONS.map(
              (k) => (
                <SelectItem
                  key={k}
                  value={String(k)}
                >
                  {k}
                </SelectItem>
              )
            )}
          </SelectContent>
        </Select>
      </div>

      {/* =====================================================
          ACTIONS
          ===================================================== */}

      <div className="ml-auto flex items-center gap-2">

        <Button
          variant="outline"
          size="sm"
          onClick={handleExport}
          disabled={!retrievalResponse}
          className="text-sm"
        >
          <Download className="h-4 w-4" />
          Export
        </Button>

        <Button
          size="sm"
          onClick={handleRetrieve}
          disabled={
            !uploadedImage ||
            retrieval.isPending
          }
          className="text-sm"
        >
          <Search className="h-4 w-4" />

          {retrieval.isPending
            ? "Retrieving…"
            : "Retrieve"}
        </Button>

      </div>

    </div>
  );
}