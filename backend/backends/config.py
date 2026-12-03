"""
Configuration management for the Semantic Image Retrieval System.

This module provides centralized configuration management using Pydantic settings.
It handles model selection, file paths, hyperparameters, and environment-specific settings.

Design Pattern: Singleton + Strategy
- Single instance of Config loaded at application startup
- Environment variables override file-based settings
- Immutable after initialization
"""

from pathlib import Path
from typing import Literal
from pydantic_settings import BaseSettings
from pydantic import Field, validator
import logging

logger = logging.getLogger(__name__)


class ModelConfig(BaseSettings):
    """Configuration for available embedding models."""

    class Config:
        env_prefix = "MODEL_"
        env_file = ".env"
        env_file_encoding = "utf-8"

    # Available CLIP models
    # Format: "model_name": "huggingface_model_id"
    available_clip_models: dict = Field(
    default={
        "clip_vitb32": "ViT-B/32",
        "clip_vitb16": "ViT-B/16",
    },
    description="Mapping of model IDs to OpenAI CLIP model names",
    )

    # Default model to use if none specified
    default_model: str = Field(
        default="clip_vitb32",
        description="Default embedding model to use",
    )

    # Model embedding dimensions
    embedding_dimensions: dict = Field(
        default={
            "clip_vitb32": 512,
            "clip_vitb16": 512,
        },
        description="Embedding dimension for each model",
    )

    @validator("default_model")
    def validate_default_model(cls, v, values):
        """Ensure default model exists in available models."""
        if "available_clip_models" in values:
            available = values["available_clip_models"]
            if v not in available:
                raise ValueError(
                    f"Default model '{v}' not in available models: {list(available.keys())}"
                )
        return v


class StorageConfig(BaseSettings):
    """Configuration for file system storage."""

    class Config:
        env_prefix = "STORAGE_"
        env_file = ".env"
        env_file_encoding = "utf-8"

    # Base storage directory
    base_path: Path = Field(
        default=Path("./data"),
        description="Base directory for all indexed data",
    )

    # Subdirectories
    images_dir: Path = Field(
        default=Path("images"),
        description="Directory containing original images",
    )

    embeddings_dir: Path = Field(
        default=Path("embeddings"),
        description="Directory for storing embeddings (numpy arrays)",
    )

    indices_dir: Path = Field(
        default=Path("indices"),
        description="Directory for FAISS indices",
    )

    projections_dir: Path = Field(
        default=Path("projections"),
        description="Directory for dimensionality reduction projections",
    )

    metadata_dir: Path = Field(
        default=Path("metadata"),
        description="Directory for image metadata (JSON files)",
    )

    cache_dir: Path = Field(
        default=Path("cache"),
        description="Directory for temporary cache files",
    )

    @property
    def full_images_path(self) -> Path:
        """Get full path to images directory."""
        return self.base_path / self.images_dir

    @property
    def full_embeddings_path(self) -> Path:
        """Get full path to embeddings directory."""
        return self.base_path / self.embeddings_dir

    @property
    def full_indices_path(self) -> Path:
        """Get full path to indices directory."""
        return self.base_path / self.indices_dir

    @property
    def full_projections_path(self) -> Path:
        """Get full path to projections directory."""
        return self.base_path / self.projections_dir

    @property
    def full_metadata_path(self) -> Path:
        """Get full path to metadata directory."""
        return self.base_path / self.metadata_dir

    @property
    def full_cache_path(self) -> Path:
        """Get full path to cache directory."""
        return self.base_path / self.cache_dir


class FaissConfig(BaseSettings):
    """Configuration for FAISS indexing."""

    class Config:
        env_prefix = "FAISS_"
        env_file = ".env"
        env_file_encoding = "utf-8"

    # Index type: "flat", "ivf", "hnsw"
    index_type: Literal["flat", "ivf", "hnsw"] = Field(
        default="flat",
        description="Type of FAISS index to build",
    )

    # IVF-specific parameters
    n_clusters: int = Field(
        default=256,
        description="Number of clusters for IVF index",
    )

    # HNSW-specific parameters
    hnsw_ef: int = Field(
        default=40,
        description="EF parameter for HNSW index",
    )

    hnsw_m: int = Field(
        default=16,
        description="M parameter for HNSW index",
    )

    # Common parameters
    use_gpu: bool = Field(
        default=False,
        description="Whether to use GPU for FAISS operations",
    )

    batch_size: int = Field(
        default=256,
        description="Batch size for adding vectors to index",
    )


class ReducerConfig(BaseSettings):
    """Configuration for dimensionality reduction."""

    class Config:
        env_prefix = "REDUCER_"
        env_file = ".env"
        env_file_encoding = "utf-8"

    # PCA configuration
    pca_n_components: int = Field(
        default=2,
        description="Number of PCA components for visualization",
    )

    # t-SNE configuration
    tsne_n_components: int = Field(
        default=2,
        description="Number of t-SNE components",
    )

    tsne_perplexity: float = Field(
        default=30.0,
        description="Perplexity parameter for t-SNE",
    )

    tsne_learning_rate: float = Field(
        default=200.0,
        description="Learning rate for t-SNE",
    )

    tsne_n_iter: int = Field(
        default=1000,
        description="Number of iterations for t-SNE",
    )

    tsne_random_state: int = Field(
        default=42,
        description="Random seed for t-SNE reproducibility",
    )

    # UMAP configuration
    umap_n_components: int = Field(
        default=2,
        description="Number of UMAP components",
    )

    umap_n_neighbors: int = Field(
        default=15,
        description="n_neighbors parameter for UMAP",
    )

    umap_min_dist: float = Field(
        default=0.1,
        description="min_dist parameter for UMAP",
    )

    umap_metric: str = Field(
        default="cosine",
        description="Distance metric for UMAP",
    )

    umap_random_state: int = Field(
        default=42,
        description="Random seed for UMAP reproducibility",
    )


class RetrievalConfig(BaseSettings):
    """Configuration for retrieval behavior."""

    class Config:
        env_prefix = "RETRIEVAL_"
        env_file = ".env"
        env_file_encoding = "utf-8"

    # Default top-K for retrieval
    default_top_k: int = Field(
        default=10,
        description="Default number of results to retrieve",
    )

    max_top_k: int = Field(
        default=100,
        description="Maximum allowed top-K value",
    )

    # Similarity threshold
    min_similarity_threshold: float = Field(
        default=0.0,
        description="Minimum similarity score to return a result",
    )

    # Whether to return similarity scores
    return_similarity_scores: bool = Field(
        default=True,
        description="Include similarity scores in results",
    )


class ProcessingConfig(BaseSettings):
    """Configuration for image processing."""

    class Config:
        env_prefix = "PROCESSING_"
        env_file = ".env"
        env_file_encoding = "utf-8"

    # Image preprocessing
    target_image_size: tuple = Field(
        default=(224, 224),
        description="Target image size for CLIP models",
    )

    # Number of CPU threads for parallel processing
    num_workers: int = Field(
        default=4,
        description="Number of worker threads for data loading",
    )

    # Device configuration
    device: Literal["cpu", "cuda", "mps"] = Field(
        default="cpu",
        description="Device to use for model inference",
    )

    # Batch processing
    embedding_batch_size: int = Field(
        default=32,
        description="Batch size for embedding generation",
    )


class LoggingConfig(BaseSettings):
    """Configuration for logging."""

    class Config:
        env_prefix = "LOGGING_"
        env_file = ".env"
        env_file_encoding = "utf-8"

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="Logging level",
    )

    format: str = Field(
        default="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        description="Log message format",
    )


class AppConfig(BaseSettings):
    """Main application configuration combining all sub-configs."""

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

    # Environment
    environment: Literal["development", "production", "testing"] = Field(
        default="development",
        description="Application environment",
    )

    # API configuration
    api_title: str = Field(
        default="Semantic Image Retrieval API",
        description="API title",
    )

    api_version: str = Field(
        default="1.0.0",
        description="API version",
    )

    api_host: str = Field(
        default="0.0.0.0",
        description="API host",
    )

    api_port: int = Field(
        default=8000,
        description="API port",
    )

    # Sub-configurations
    models: ModelConfig = Field(default_factory=ModelConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    faiss: FaissConfig = Field(default_factory=FaissConfig)
    reducers: ReducerConfig = Field(default_factory=ReducerConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    processing: ProcessingConfig = Field(default_factory=ProcessingConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    def __init__(self, **data):
        """Initialize configuration and validate paths."""
        super().__init__(**data)
        self._validate_paths()

    def _validate_paths(self) -> None:
        """Validate that storage paths are valid."""
        try:
            # Create base path if it doesn't exist
            self.storage.base_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"Storage base path: {self.storage.base_path.absolute()}")
        except Exception as e:
            logger.error(f"Failed to validate storage paths: {e}")
            raise

    def is_production(self) -> bool:
        """Check if running in production environment."""
        return self.environment == "production"

    def is_development(self) -> bool:
        """Check if running in development environment."""
        return self.environment == "development"

    def is_testing(self) -> bool:
        """Check if running in test environment."""
        return self.environment == "testing"

    def get_model_config(self, model_id: str) -> dict:
        """Get configuration for a specific model.
        
        Args:
            model_id: Model identifier (e.g., "clip_vitb32")
            
        Returns:
            Dictionary with model configuration
            
        Raises:
            ValueError: If model not found
        """
        if model_id not in self.models.available_clip_models:
            raise ValueError(
                f"Model '{model_id}' not available. "
                f"Available: {list(self.models.available_clip_models.keys())}"
            )
        
        return {
    "model_id": model_id,
    "model_name": self.models.available_clip_models[model_id],
    "embedding_dim": self.models.embedding_dimensions[model_id],
        }

    def get_available_models(self) -> list[str]:
        """Get list of available model IDs."""
        return list(self.models.available_clip_models.keys())


# Global configuration instance
# This will be initialized once at application startup
_config: AppConfig | None = None


def get_config() -> AppConfig:
    """Get or create the global configuration instance.
    
    This function ensures a single configuration instance exists
    throughout the application lifetime.
    
    Returns:
        AppConfig: The global configuration instance
    """
    global _config
    if _config is None:
        _config = AppConfig()
        logger.info(
            f"Configuration loaded. Environment: {_config.environment}, "
            f"Available models: {_config.get_available_models()}"
        )
    return _config


def reset_config() -> None:
    """Reset the global configuration instance.
    
    This is primarily used for testing purposes.
    """
    global _config
    _config = None