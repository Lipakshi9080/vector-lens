"""
Vector similarity index implementation using FAISS.

This module provides:
1. FaissIndex - Wrapper around FAISS indices
2. Support for multiple index types (Flat, IVF, HNSW)
3. Top-K similarity search
4. Batch operations
5. Index serialization

Design Pattern: Adapter + Strategy
- BaseVectorIndex is the interface
- FaissIndex adapts FAISS to the interface
- Index type selection = Strategy pattern
"""

import logging
from pathlib import Path
from typing import Optional, Tuple, List
import time

import numpy as np
import faiss

from backends.config import get_config
from backends.core import (
    VectorIndex,
    IndexType,
    RetrievalError,
    StorageError,
)

logger = logging.getLogger(__name__)


# ============================================================================
# SIMILARITY UTILITIES
# ============================================================================

def compute_cosine_similarity(
    query_vector: np.ndarray,
    reference_vectors: np.ndarray,
) -> np.ndarray:
    """Compute cosine similarity between query and reference vectors.
    
    For L2-normalized vectors, cosine_similarity = dot_product
    
    Args:
        query_vector: Vector of shape (dim,)
        reference_vectors: Matrix of shape (num_vectors, dim)
        
    Returns:
        Similarity scores of shape (num_vectors,)
    """
    # For normalized vectors: cosine_sim = dot_product
    similarities = reference_vectors @ query_vector
    return similarities


def convert_l2_to_cosine_distances(
    l2_distances: np.ndarray,
    embedding_dim: int,
) -> np.ndarray:
    """Convert L2 distances to cosine similarities.
    
    For normalized vectors:
    cosine_sim = 1 - (L2_distance^2 / 2)
    
    Args:
        l2_distances: L2 distances from FAISS
        embedding_dim: Dimension of embeddings
        
    Returns:
        Cosine similarities in range [0, 2] (typically [0, 1] for normalized)
    """
    # FAISS returns squared L2 distance
    # For normalized vectors: cos_sim ≈ 1 - (dist^2 / 2)
    cosine_sim = 1.0 - (l2_distances ** 2) / 2.0
    return np.clip(cosine_sim, 0.0, 1.0)  # Clip to valid range


# ============================================================================
# FAISS INDEX WRAPPER
# ============================================================================

class FaissIndex(VectorIndex):
    """
    FAISS-based vector similarity index.
    
    Supports multiple index types:
    - Flat: Brute-force, exact (good for <1M vectors)
    - IVF: Approximate, fast (good for 1M+ vectors)
    - HNSW: Approximate, memory-efficient
    
    Wraps FAISS to provide:
    - Consistent interface (BaseVectorIndex)
    - Serialization/deserialization
    - Batch operations
    - Cosine similarity support
    """

    def __init__(
        self,
        dimension: int,
        index_type: Optional[str] = None,
        config=None,
    ):
        """Initialize FAISS index.
        
        Args:
            dimension: Vector dimension (e.g., 512 for CLIP)
            index_type: "flat", "ivf", "hnsw" (default from config)
            config: AppConfig instance (default: get_config())
            
        Raises:
            RetrievalError: If index creation fails
        """
        self.dimension = dimension
        self.config = config or get_config()
        
        if index_type is None:
            index_type = self.config.faiss.index_type
        
        self.index_type = index_type
        self.index = None
        self._id_to_index = {}  # Map from ID to FAISS index position
        self._index_to_id = {}  # Map from FAISS index position to ID
        self._vector_count = 0
        
        logger.info(
            f"Initialized FaissIndex: type={index_type}, dimension={dimension}"
        )

    def _create_index(self) -> faiss.Index:
        """Create appropriate FAISS index based on config.
        
        Returns:
            FAISS index object
            
        Raises:
            RetrievalError: If index creation fails
        """
        try:
            if self.index_type == "flat":
                # Brute-force: exact nearest neighbors
                # Good for <1M vectors, requires O(n) memory
                index = faiss.IndexFlatL2(self.dimension)
                
            elif self.index_type == "ivf":
                # Inverted file: approximate but fast
                # Uses clustering, good for 1M+ vectors
                n_clusters = self.config.faiss.n_clusters
                quantizer = faiss.IndexFlatL2(self.dimension)
                index = faiss.IndexIVFFlat(quantizer, self.dimension, n_clusters)
                # Need to train on sample vectors
                index.nprobe = 64  # Search parameter
                
            elif self.index_type == "hnsw":
                # Hierarchical navigable small world
                # Approximate, memory-efficient, good all-around
                index = faiss.IndexHNSWFlat(self.dimension, self.config.faiss.hnsw_m)
                index.hnsw.efConstruction = self.config.faiss.hnsw_ef
                
            else:
                raise ValueError(f"Unknown index type: {self.index_type}")
            
            # Use GPU if configured
            if self.config.faiss.use_gpu and faiss.get_num_gpus() > 0:
                res = faiss.StandardGpuResources()
                index = faiss.index_cpu_to_gpu(res, 0, index)
            
            return index
            
        except Exception as e:
            raise RetrievalError(f"Failed to create FAISS index: {e}")

    def _ensure_index(self) -> None:
        """Create index if it doesn't exist."""
        if self.index is None:
            self.index = self._create_index()

    def add_vectors(
        self,
        vectors: np.ndarray,
        ids: List[str],
    ) -> None:
        """Add vectors to the index.
        
        Args:
            vectors: Array of shape (num_vectors, dimension)
            ids: List of vector identifiers
            
        Raises:
            RetrievalError: If addition fails
        """
        if len(vectors) != len(ids):
            raise RetrievalError(
                f"Vectors count ({len(vectors)}) != IDs count ({len(ids)})"
            )
        
        if vectors.shape[1] != self.dimension:
            raise RetrievalError(
                f"Vector dimension ({vectors.shape[1]}) != "
                f"index dimension ({self.dimension})"
            )
        
        if len(vectors) == 0:
            logger.warning("Adding empty vector batch")
            return
        
        try:
            # Ensure index exists
            self._ensure_index()
            
            # Convert to float32 (required by FAISS)
            vectors_f32 = vectors.astype(np.float32)
            
            # Store mapping
            start_idx = self._vector_count
            for i, vector_id in enumerate(ids):
                self._id_to_index[vector_id] = start_idx + i
                self._index_to_id[start_idx + i] = vector_id
            
            # Add to index
            if self.index_type == "ivf" and self._vector_count == 0:
                # IVF needs training on initial vectors
                self.index.train(vectors_f32)
            
            self.index.add(vectors_f32)
            self._vector_count += len(vectors)
            
            logger.info(
                f"Added {len(vectors)} vectors to index. Total: {self._vector_count}"
            )
            
        except Exception as e:
            raise RetrievalError(f"Failed to add vectors: {e}")

    def search(
        self,
        query_vector: np.ndarray,
        k: int,
    ) -> Tuple[List[str], np.ndarray]:
        """Search for nearest neighbors.
        
        Args:
            query_vector: Query vector of shape (dimension,)
            k: Number of nearest neighbors
            
        Returns:
            Tuple of (ids, similarity_scores)
            - ids: List of k nearest neighbor IDs
            - similarity_scores: Array of shape (k,) with cosine similarities
            
        Raises:
            RetrievalError: If search fails
        """
        if self.index is None:
            raise RetrievalError("Index is empty. Add vectors first.")
        
        if k > self.size():
            logger.warning(
                f"Requested k={k} but index has {self.size()} vectors. "
                f"Returning all vectors."
            )
            k = min(k, self.size())
        
        try:
            # Ensure query is float32 and has batch dimension
            query_f32 = query_vector.astype(np.float32).reshape(1, -1)
            
            # Search FAISS (returns L2 distances)
            distances, faiss_indices = self.index.search(query_f32, k)
            distances = distances[0]  # Remove batch dimension
            faiss_indices = faiss_indices[0]
            
            # Convert distances to cosine similarities
            similarities = convert_l2_to_cosine_distances(distances, self.dimension)
            
            # Map FAISS indices to IDs
            result_ids = [
                self._index_to_id[int(idx)]
                for idx in faiss_indices
            ]
            
            return result_ids, similarities
            
        except Exception as e:
            raise RetrievalError(f"Search failed: {e}")

    def batch_search(
        self,
        query_vectors: np.ndarray,
        k: int,
    ) -> List[Tuple[List[str], np.ndarray]]:
        """Search for nearest neighbors of multiple query vectors.
        
        Args:
            query_vectors: Array of shape (num_queries, dimension)
            k: Number of nearest neighbors per query
            
        Returns:
            List of (ids, similarities) tuples, one per query
            
        Raises:
            RetrievalError: If search fails
        """
        if self.index is None:
            raise RetrievalError("Index is empty. Add vectors first.")
        
        if query_vectors.shape[1] != self.dimension:
            raise RetrievalError(
                f"Query dimension ({query_vectors.shape[1]}) != "
                f"index dimension ({self.dimension})"
            )
        
        try:
            # Ensure float32
            queries_f32 = query_vectors.astype(np.float32)
            
            # Batch search
            distances, faiss_indices = self.index.search(queries_f32, k)
            
            # Convert each result
            results = []
            for q_idx in range(len(query_vectors)):
                distances_q = distances[q_idx]
                indices_q = faiss_indices[q_idx]
                
                # Convert to similarities
                similarities = convert_l2_to_cosine_distances(
                    distances_q,
                    self.dimension
                )
                
                # Map to IDs
                ids = [self._index_to_id[int(idx)] for idx in indices_q]
                results.append((ids, similarities))
            
            logger.debug(f"Batch search completed for {len(query_vectors)} queries")
            return results
            
        except Exception as e:
            raise RetrievalError(f"Batch search failed: {e}")

    def save(self, path: Path) -> None:
        """Save index to disk.
        
        Args:
            path: Path to save index
            
        Raises:
            StorageError: If save fails
        """
        if self.index is None:
            raise StorageError("Cannot save empty index")
        
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            
            # Move to CPU if on GPU
            index = self.index
            if faiss.get_num_gpus() > 0 and isinstance(index, faiss.GpuIndex):
                index = faiss.index_gpu_to_cpu(index)
            
            # Save index
            faiss.write_index(index, str(path))
            
            logger.info(f"Saved index to {path}")
            
        except Exception as e:
            raise StorageError(f"Failed to save index: {e}")

    def load(self, path: Path) -> None:
        """Load index from disk.
        
        Args:
            path: Path to index file
            
        Raises:
            StorageError: If load fails
        """
        if not path.exists():
            raise StorageError(f"Index file not found: {path}")
        
        try:
            # Load from disk
            index = faiss.read_index(str(path))
            
            # Verify dimension
            if index.d != self.dimension:
                raise StorageError(
                    f"Loaded index dimension ({index.d}) != "
                    f"expected dimension ({self.dimension})"
                )
            
            # Move to GPU if configured
            if self.config.faiss.use_gpu and faiss.get_num_gpus() > 0:
                res = faiss.StandardGpuResources()
                index = faiss.index_cpu_to_gpu(res, 0, index)
            
            self.index = index
            self._vector_count = index.ntotal
            
            logger.info(f"Loaded index from {path}. Vectors: {self._vector_count}")
            
        except StorageError:
            raise
        except Exception as e:
            raise StorageError(f"Failed to load index: {e}")

    def size(self) -> int:
        """Get number of vectors in index.
        
        Returns:
            Number of indexed vectors
        """
        if self.index is None:
            return 0
        return self.index.ntotal

    def dimension(self) -> int:
        """Get vector dimension.
        
        Returns:
            Dimension of vectors
        """
        return self.dimension


# ============================================================================
# INDEX BUILDER (Helper for offline indexing)
# ============================================================================

class IndexBuilder:
    """Helper class for building indices from embeddings.
    
    Handles:
    - Creating indices for multiple models
    - Training (for IVF)
    - Batch addition of embeddings
    - Progress logging
    """

    def __init__(self, config=None):
        """Initialize builder.
        
        Args:
            config: AppConfig instance
        """
        self.config = config or get_config()

    def build_index(
        self,
        embeddings: np.ndarray,
        image_ids: List[str],
        dimension: int,
        index_type: Optional[str] = None,
    ) -> FaissIndex:
        """Build a complete index from embeddings.
        
        Args:
            embeddings: Array of shape (num_images, dimension)
            image_ids: List of image IDs
            dimension: Embedding dimension
            index_type: Type of index (default from config)
            
        Returns:
            Built FaissIndex
            
        Raises:
            RetrievalError: If building fails
        """
        if len(embeddings) != len(image_ids):
            raise RetrievalError(
                f"Embeddings count ({len(embeddings)}) != "
                f"IDs count ({len(image_ids)})"
            )
        
        logger.info(
            f"Building index for {len(embeddings)} embeddings, "
            f"dimension {dimension}, type {index_type or self.config.faiss.index_type}"
        )
        
        start_time = time.time()
        
        # Create index
        index = FaissIndex(dimension, index_type, self.config)
        
        # Add vectors in batches
        batch_size = self.config.faiss.batch_size
        for batch_start in range(0, len(embeddings), batch_size):
            batch_end = min(batch_start + batch_size, len(embeddings))
            batch_emb = embeddings[batch_start:batch_end]
            batch_ids = image_ids[batch_start:batch_end]
            
            index.add_vectors(batch_emb, batch_ids)
            
            progress = batch_end / len(embeddings) * 100
            logger.debug(f"Index building progress: {progress:.1f}%")
        
        elapsed = time.time() - start_time
        logger.info(f"Index built in {elapsed:.2f}s. Vectors: {index.size()}")
        
        return index


# ============================================================================
# SIMILARITY SEARCH SERVICE (Higher-level API)
# ============================================================================

class SimilaritySearcher:
    """High-level similarity search interface.
    
    Wraps FaissIndex to provide:
    - Convenient query API
    - Result filtering and ranking
    - Metrics collection
    """

    def __init__(self, index: FaissIndex):
        """Initialize searcher.
        
        Args:
            index: FaissIndex instance
        """
        self.index = index

    def search_similar(
        self,
        query_embedding: np.ndarray,
        k: int,
        min_similarity: float = 0.0,
    ) -> Tuple[List[str], np.ndarray]:
        """Search for similar embeddings with filtering.
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results to retrieve
            min_similarity: Minimum similarity threshold (0-1)
            
        Returns:
            Tuple of (ids, similarities)
            
        Raises:
            RetrievalError: If search fails
        """
        # Get results
        ids, similarities = self.index.search(query_embedding, k)
        
        # Filter by similarity threshold
        if min_similarity > 0.0:
            filtered_ids = []
            filtered_sims = []
            for id, sim in zip(ids, similarities):
                if sim >= min_similarity:
                    filtered_ids.append(id)
                    filtered_sims.append(sim)
            
            return filtered_ids, np.array(filtered_sims)
        
        return ids, similarities

    def search_batch(
        self,
        query_embeddings: np.ndarray,
        k: int,
    ) -> List[Tuple[List[str], np.ndarray]]:
        """Batch search with results.
        
        Args:
            query_embeddings: Array of query embeddings
            k: Number of results per query
            
        Returns:
            List of (ids, similarities) tuples
        """
        return self.index.batch_search(query_embeddings, k)