"""
Core data models, interfaces, and exceptions.

This module defines:
1. Pydantic models for API requests/responses
2. Data Transfer Objects (DTOs) for internal communication
3. Abstract base classes (interfaces) for extensibility
4. Custom exception hierarchy

Design Pattern: Abstract Base Classes + Dataclasses
- Pydantic for external API contracts
- ABC for internal abstraction
- Type safety throughout the codebase
"""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Optional, Sequence
from enum import Enum
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field, validator


# ============================================================================
# EXCEPTIONS
# ============================================================================

class SemanticSearchException(Exception):
    """Base exception for the semantic image retrieval system."""
    pass


class ModelNotFoundError(SemanticSearchException):
    """Raised when a requested model is not available."""
    pass


class IndexNotFoundError(SemanticSearchException):
    """Raised when a FAISS index is not found."""
    pass


class InvalidImageError(SemanticSearchException):
    """Raised when an image cannot be processed."""
    pass


class EmbeddingGenerationError(SemanticSearchException):
    """Raised when embedding generation fails."""
    pass


class RetrievalError(SemanticSearchException):
    """Raised when retrieval operation fails."""
    pass


class StorageError(SemanticSearchException):
    """Raised when storage operation fails."""
    pass


class ProjectionError(SemanticSearchException):
    """Raised when dimensionality reduction fails."""
    pass


class ValidationError(SemanticSearchException):
    """Raised when input validation fails."""
    pass


# ============================================================================
# ENUMS
# ============================================================================

class ModelType(str, Enum):
    """Supported model types."""
    CLIP = "clip"
    DINOV2 = "dinov2"
    DINOV3 = "dinov3"
    SIGLIP = "siglip"


class ReducerType(str, Enum):
    """Supported dimensionality reduction methods."""
    PCA = "pca"
    TSNE = "tsne"
    UMAP = "umap"


class IndexType(str, Enum):
    """Supported FAISS index types."""
    FLAT = "flat"
    IVF = "ivf"
    HNSW = "hnsw"


# ============================================================================
# API REQUEST/RESPONSE MODELS (Pydantic)
# ============================================================================

class HealthCheckResponse(BaseModel):
    """Response for health check endpoint."""
    status: str = Field(..., description="Health status")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    version: str = Field(..., description="API version")


class AvailableModelsResponse(BaseModel):
    """Response listing available models."""
    available_models: list[str] = Field(..., description="List of model IDs")
    default_model: str = Field(..., description="Default model ID")
    embedding_dimensions: dict[str, int] = Field(
        ..., description="Embedding dimensions per model"
    )


class EmbeddingRequest(BaseModel):
    """Request to generate embedding for an uploaded image."""
    model_id: str = Field(..., description="Model ID (e.g., 'clip_vitb32')")
    
    class Config:
        schema_extra = {
            "example": {
                "model_id": "clip_vitb32",
            }
        }


class EmbeddingResponse(BaseModel):
    """Response containing generated embedding."""
    model_id: str = Field(..., description="Model used for embedding")
    embedding_dimension: int = Field(..., description="Dimension of embedding")
    embedding_generated_ms: float = Field(..., description="Time to generate (ms)")
    
    class Config:
        schema_extra = {
            "example": {
                "model_id": "clip_vitb32",
                "embedding_dimension": 512,
                "embedding_generated_ms": 145.3,
            }
        }


class RetrievalRequest(BaseModel):
    """Request for image retrieval."""
    model_id: str = Field(..., description="Embedding model to use")
    top_k: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Number of results to retrieve"
    )
    include_scores: bool = Field(
        default=True,
        description="Include similarity scores"
    )
    
    class Config:
        schema_extra = {
            "example": {
                "model_id": "clip_vitb32",
                "top_k": 10,
                "include_scores": True,
            }
        }


class RetrievalResultItem(BaseModel):
    """Single retrieved image result."""
    image_id: str = Field(..., description="Unique image identifier")
    image_path: str = Field(..., description="Relative path to image")
    similarity_score: float = Field(..., description="Cosine similarity score")
    rank: int = Field(..., description="Rank in results (1-indexed)")
    
    class Config:
        schema_extra = {
            "example": {
                "image_id": "img_001",
                "image_path": "images/sample.jpg",
                "similarity_score": 0.95,
                "rank": 1,
            }
        }


class RetrievalResponse(BaseModel):
    """Response containing retrieved images."""
    query_image_id: str = Field(..., description="ID of query image")
    model_id: str = Field(..., description="Model used for retrieval")
    top_k_requested: int = Field(..., description="Requested top-K")
    results_count: int = Field(..., description="Actual number of results")
    results: list[RetrievalResultItem] = Field(..., description="Retrieved images")
    retrieval_time_ms: float = Field(..., description="Query time (ms)")
    
    class Config:
        schema_extra = {
            "example": {
                "query_image_id": "query_001",
                "model_id": "clip_vitb32",
                "top_k_requested": 10,
                "results_count": 10,
                "results": [
                    {
                        "image_id": "img_001",
                        "image_path": "images/sample.jpg",
                        "similarity_score": 0.95,
                        "rank": 1,
                    }
                ],
                "retrieval_time_ms": 42.5,
            }
        }


class ProjectionRequest(BaseModel):
    """Request to generate dimensionality reduction projection."""
    reducer_type: ReducerType = Field(..., description="Reduction method")
    model_id: str = Field(..., description="Model used for embeddings")
    
    class Config:
        schema_extra = {
            "example": {
                "reducer_type": "umap",
                "model_id": "clip_vitb32",
            }
        }


class ProjectionPoint(BaseModel):
    """Single point in 2D projection space."""
    image_id: str = Field(..., description="Image identifier")
    image_path: str = Field(..., description="Image path")
    x: float = Field(..., description="X coordinate")
    y: float = Field(..., description="Y coordinate")
    highlighted: bool = Field(
        default=False,
        description="Highlight if in retrieval results"
    )
    
    class Config:
        schema_extra = {
            "example": {
                "image_id": "img_001",
                "image_path": "images/sample.jpg",
                "x": 0.5,
                "y": 0.3,
                "highlighted": False,
            }
        }


class ProjectionResponse(BaseModel):
    """Response containing projection data for visualization."""
    reducer_type: ReducerType = Field(..., description="Reducer used")
    model_id: str = Field(..., description="Model used for embeddings")
    total_points: int = Field(..., description="Total number of points")
    points: list[ProjectionPoint] = Field(..., description="2D projected points")
    projection_time_ms: float = Field(..., description="Computation time (ms)")
    highlighted_count: int = Field(
        default=0,
        description="Number of highlighted points"
    )
    
    class Config:
        schema_extra = {
            "example": {
                "reducer_type": "umap",
                "model_id": "clip_vitb32",
                "total_points": 1000,
                "points": [
                    {
                        "image_id": "img_001",
                        "image_path": "images/sample.jpg",
                        "x": 0.5,
                        "y": 0.3,
                        "highlighted": False,
                    }
                ],
                "projection_time_ms": 2341.5,
                "highlighted_count": 0,
            }
        }


class MetricsResponse(BaseModel):
    """Performance metrics for retrieval operations."""
    model_id: str = Field(..., description="Model used")
    total_indexed_images: int = Field(..., description="Total images in index")
    average_retrieval_time_ms: float = Field(
        ..., description="Average retrieval time"
    )
    embedding_dimension: int = Field(..., description="Embedding dimension")
    index_type: IndexType = Field(..., description="FAISS index type")
    
    class Config:
        schema_extra = {
            "example": {
                "model_id": "clip_vitb32",
                "total_indexed_images": 1000,
                "average_retrieval_time_ms": 45.2,
                "embedding_dimension": 512,
                "index_type": "flat",
            }
        }


class ErrorResponse(BaseModel):
    """Standard error response."""
    error: str = Field(..., description="Error message")
    error_type: str = Field(..., description="Type of error")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    request_id: Optional[str] = Field(None, description="Unique request ID")
    
    class Config:
        schema_extra = {
            "example": {
                "error": "Image processing failed",
                "error_type": "InvalidImageError",
                "timestamp": "2024-01-15T10:30:00Z",
                "request_id": "req_12345",
            }
        }


# ============================================================================
# DATA TRANSFER OBJECTS (DTOs) - Internal Communication
# ============================================================================

class ImageMetadata(BaseModel):
    """Metadata for an indexed image."""
    image_id: str = Field(..., description="Unique image ID")
    image_path: Path = Field(..., description="Path to image file")
    file_size_bytes: int = Field(..., description="File size in bytes")
    width: int = Field(..., description="Image width in pixels")
    height: int = Field(..., description="Image height in pixels")
    format: str = Field(..., description="Image format (JPEG, PNG, etc.)")
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="When image was indexed"
    )
    
    class Config:
        arbitrary_types_allowed = True


class EmbeddingData(BaseModel):
    """Embedding vector with associated metadata."""
    image_id: str = Field(..., description="Image identifier")
    model_id: str = Field(..., description="Model used for embedding")
    embedding: np.ndarray = Field(..., description="Embedding vector")
    dimension: int = Field(..., description="Vector dimension")
    generated_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="When embedding was generated"
    )
    
    class Config:
        arbitrary_types_allowed = True


class RetrievalResult(BaseModel):
    """Internal retrieval result before API serialization."""
    image_id: str
    image_path: Path
    similarity_score: float
    rank: int
    metadata: Optional[ImageMetadata] = None
    
    class Config:
        arbitrary_types_allowed = True


class ProjectionData(BaseModel):
    """Dimensionality reduction result."""
    image_id: str
    image_path: Path
    reduced_vector: np.ndarray  # 2D array
    reducer_type: ReducerType
    model_id: str
    
    class Config:
        arbitrary_types_allowed = True


# ============================================================================
# ABSTRACT BASE CLASSES (Interfaces)
# ============================================================================

class BaseEmbeddingModel(ABC):
    """Abstract base class for embedding models.
    
    All embedding models (CLIP, DINOv2, etc.) must implement this interface.
    This allows swapping models without changing retrieval pipelines.
    """

    @abstractmethod
    def load_model(self) -> None:
        """Load the model into memory (CPU or GPU).
        
        Raises:
            EmbeddingGenerationError: If model loading fails
        """
        pass

    @abstractmethod
    def unload_model(self) -> None:
        """Unload model from memory to free resources."""
        pass

    @abstractmethod
    def preprocess(self, image_path: Path) -> Any:
        """Preprocess image for model input.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Preprocessed image tensor/array
            
        Raises:
            InvalidImageError: If image cannot be loaded/processed
        """
        pass

    @abstractmethod
    def generate_embedding(self, image_path: Path) -> np.ndarray:
        """Generate embedding for a single image.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Embedding vector of shape (embedding_dimension,)
            
        Raises:
            InvalidImageError: If image invalid
            EmbeddingGenerationError: If generation fails
        """
        pass

    @abstractmethod
    def batch_generate(
        self, 
        image_paths: Sequence[Path],
        batch_size: int = 32
    ) -> np.ndarray:
        """Generate embeddings for multiple images.
        
        Args:
            image_paths: Sequence of paths to image files
            batch_size: Number of images per batch
            
        Returns:
            Embeddings of shape (num_images, embedding_dimension)
            
        Raises:
            InvalidImageError: If any image is invalid
            EmbeddingGenerationError: If generation fails
        """
        pass

    @abstractmethod
    def embedding_dimension(self) -> int:
        """Get the embedding dimension for this model.
        
        Returns:
            Dimension of embedding vectors
        """
        pass

    @abstractmethod
    def model_id(self) -> str:
        """Get unique identifier for this model.
        
        Returns:
            Model ID (e.g., 'clip_vitb32')
        """
        pass


class VectorIndex(ABC):
    """Abstract base class for vector similarity indices.
    
    Implementations: FAISS with different index types (Flat, IVF, HNSW)
    """

    @abstractmethod
    def add_vectors(self, vectors: np.ndarray, ids: list[str]) -> None:
        """Add vectors to the index.
        
        Args:
            vectors: Array of shape (num_vectors, dimension)
            ids: List of vector identifiers
            
        Raises:
            RetrievalError: If addition fails
        """
        pass

    @abstractmethod
    def search(
        self,
        query_vector: np.ndarray,
        k: int
    ) -> tuple[list[str], np.ndarray]:
        """Search for nearest neighbors.
        
        Args:
            query_vector: Query vector of shape (dimension,)
            k: Number of nearest neighbors to return
            
        Returns:
            Tuple of (ids, distances/scores)
            
        Raises:
            RetrievalError: If search fails
        """
        pass

    @abstractmethod
    def batch_search(
        self,
        query_vectors: np.ndarray,
        k: int
    ) -> list[tuple[list[str], np.ndarray]]:
        """Search for nearest neighbors of multiple query vectors.
        
        Args:
            query_vectors: Array of shape (num_queries, dimension)
            k: Number of nearest neighbors per query
            
        Returns:
            List of (ids, scores) tuples
            
        Raises:
            RetrievalError: If search fails
        """
        pass

    @abstractmethod
    def save(self, path: Path) -> None:
        """Save index to disk.
        
        Args:
            path: Path to save index
            
        Raises:
            StorageError: If save fails
        """
        pass

    @abstractmethod
    def load(self, path: Path) -> None:
        """Load index from disk.
        
        Args:
            path: Path to index file
            
        Raises:
            StorageError: If load fails
        """
        pass

    @abstractmethod
    def size(self) -> int:
        """Get number of vectors in index.
        
        Returns:
            Number of indexed vectors
        """
        pass

    @abstractmethod
    def dimension(self) -> int:
        """Get vector dimension.
        
        Returns:
            Dimension of vectors in index
        """
        pass


class DimensionalityReducer(ABC):
    """Abstract base class for dimensionality reduction.
    
    Implementations: PCA, t-SNE, UMAP
    """

    @abstractmethod
    def fit(self, data: np.ndarray) -> None:
        """Fit the reducer to data.
        
        Args:
            data: Array of shape (num_samples, num_features)
            
        Raises:
            ProjectionError: If fitting fails
        """
        pass

    @abstractmethod
    def transform(self, data: np.ndarray) -> np.ndarray:
        """Transform data to reduced space.
        
        Args:
            data: Array of shape (num_samples, num_features)
            
        Returns:
            Reduced array of shape (num_samples, n_components)
            
        Raises:
            ProjectionError: If transform fails
        """
        pass

    @abstractmethod
    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        """Fit to data and transform in one call.
        
        Args:
            data: Array of shape (num_samples, num_features)
            
        Returns:
            Reduced array of shape (num_samples, n_components)
            
        Raises:
            ProjectionError: If fitting/transform fails
        """
        pass

    @abstractmethod
    def save(self, path: Path) -> None:
        """Save fitted reducer to disk.
        
        Args:
            path: Path to save reducer
            
        Raises:
            StorageError: If save fails
        """
        pass

    @abstractmethod
    def load(self, path: Path) -> None:
        """Load fitted reducer from disk.
        
        Args:
            path: Path to reducer file
            
        Raises:
            StorageError: If load fails
        """
        pass

    @abstractmethod
    def reducer_type(self) -> ReducerType:
        """Get type of reducer.
        
        Returns:
            ReducerType enum value
        """
        pass


# ============================================================================
# FACTORY INTERFACES
# ============================================================================

class EmbeddingModelFactory(ABC):
    """Factory for creating embedding models."""

    @abstractmethod
    def create(self, model_id: str) -> BaseEmbeddingModel:
        """Create an embedding model instance.
        
        Args:
            model_id: Model identifier
            
        Returns:
            Embedding model instance
            
        Raises:
            ModelNotFoundError: If model not found
        """
        pass


class ReducerFactory(ABC):
    """Factory for creating dimensionality reducers."""

    @abstractmethod
    def create(self, reducer_type: ReducerType) -> DimensionalityReducer:
        """Create a reducer instance.
        
        Args:
            reducer_type: Type of reducer
            
        Returns:
            Dimensionality reducer instance
            
        Raises:
            ProjectionError: If reducer type not supported
        """
        pass