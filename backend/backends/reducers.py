"""
Dimensionality reduction implementations.

This module provides:
1. PCAReducer - Principal Component Analysis (fast, linear)
2. TSNEReducer - t-Distributed Stochastic Neighbor Embedding (non-linear, great clusters)
3. UMAPReducer - Uniform Manifold Approximation and Projection (fast non-linear)
4. ReducerFactory - Factory for creating reducers

Design Pattern: Strategy + Factory
- BaseReducer is the interface
- Each implementation (PCA, t-SNE, UMAP) is a strategy
- Factory creates reducers by type without tight coupling

All reducers project high-dimensional embeddings to 2D for visualization.
"""

import logging
import pickle
import time
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap

from backends.config import get_config
from backends.core import (
    DimensionalityReducer,
    ReducerType,
    ProjectionError,
    StorageError,
)

logger = logging.getLogger(__name__)


# ============================================================================
# ABSTRACT REDUCER BASE (Delegate pattern)
# ============================================================================

class BaseReducer(DimensionalityReducer):
    """Base class for all dimensionality reducers.
    
    Handles common operations like saving/loading and state management.
    """

    def __init__(self):
        """Initialize reducer."""
        self.model = None
        self.is_fitted = False
        self.n_components = 2
        logger.debug(f"Initialized {self.__class__.__name__}")

    def _save_model(self, model: object, path: Path) -> None:
        """Save fitted model using pickle.
        
        Args:
            model: Fitted model object
            path: Path to save to
            
        Raises:
            StorageError: If save fails
        """
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "wb") as f:
                pickle.dump(model, f)
            logger.debug(f"Saved model to {path}")
        except Exception as e:
            raise StorageError(f"Failed to save model: {e}")

    def _load_model(self, path: Path) -> object:
        """Load fitted model using pickle.
        
        Args:
            path: Path to load from
            
        Returns:
            Loaded model object
            
        Raises:
            StorageError: If load fails
        """
        if not path.exists():
            raise StorageError(f"Model file not found: {path}")
        
        try:
            with open(path, "rb") as f:
                model = pickle.load(f)
            logger.debug(f"Loaded model from {path}")
            return model
        except Exception as e:
            raise StorageError(f"Failed to load model: {e}")


# ============================================================================
# PCA REDUCER
# ============================================================================

class PCAReducer(BaseReducer):
    """
    Principal Component Analysis reducer.
    
    Characteristics:
    - Fast (linear transformation, O(n*d²))
    - Deterministic (same data → same projection)
    - Preserves global structure
    - Good for: Quick overview, linear manifolds
    - Bad for: Clustered data, non-linear manifolds
    
    Use when: Need fast 2D projection
    """

    def __init__(self, n_components: int = 2):
        """Initialize PCA reducer.
        
        Args:
            n_components: Number of components (default: 2 for visualization)
        """
        super().__init__()
        self.n_components = n_components
        self.model = None
        logger.info(f"Initialized PCAReducer with {n_components} components")

    def fit(self, data: np.ndarray) -> None:
        """Fit PCA to data.
        
        Args:
            data: Array of shape (num_samples, num_features)
            
        Raises:
            ProjectionError: If fitting fails
        """
        if data.shape[0] < self.n_components:
            raise ProjectionError(
                f"Number of samples ({data.shape[0]}) < "
                f"number of components ({self.n_components})"
            )
        
        try:
            logger.info(f"Fitting PCA on {data.shape[0]} samples, {data.shape[1]} features")
            start_time = time.time()
            
            self.model = PCA(n_components=self.n_components)
            self.model.fit(data)
            self.is_fitted = True
            
            elapsed = time.time() - start_time
            
            # Log explained variance
            explained_var = np.sum(self.model.explained_variance_ratio_)
            logger.info(
                f"PCA fitted in {elapsed:.2f}s. "
                f"Explained variance: {explained_var:.2%}"
            )
            
        except Exception as e:
            raise ProjectionError(f"PCA fitting failed: {e}")

    def transform(self, data: np.ndarray) -> np.ndarray:
        """Transform data to reduced space.
        
        Args:
            data: Array of shape (num_samples, num_features)
            
        Returns:
            Reduced array of shape (num_samples, n_components)
            
        Raises:
            ProjectionError: If model not fitted or transform fails
        """
        if not self.is_fitted or self.model is None:
            raise ProjectionError("Model not fitted. Call fit() first.")
        
        try:
            logger.debug(f"Transforming {data.shape[0]} samples")
            return self.model.transform(data)
        except Exception as e:
            raise ProjectionError(f"PCA transform failed: {e}")

    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        """Fit to data and transform in one call.
        
        Args:
            data: Array of shape (num_samples, num_features)
            
        Returns:
            Reduced array of shape (num_samples, n_components)
            
        Raises:
            ProjectionError: If fitting/transform fails
        """
        self.fit(data)
        return self.transform(data)

    def save(self, path: Path) -> None:
        """Save fitted PCA model.
        
        Args:
            path: Path to save model
            
        Raises:
            StorageError: If save fails
        """
        if not self.is_fitted:
            raise StorageError("Cannot save unfitted model")
        self._save_model(self.model, path)

    def load(self, path: Path) -> None:
        """Load fitted PCA model.
        
        Args:
            path: Path to model file
            
        Raises:
            StorageError: If load fails
        """
        self.model = self._load_model(path)
        self.is_fitted = True
        logger.info("Loaded PCA model")

    def reducer_type(self) -> ReducerType:
        """Get reducer type."""
        return ReducerType.PCA


# ============================================================================
# t-SNE REDUCER
# ============================================================================

class TSNEReducer(BaseReducer):
    """
    t-Distributed Stochastic Neighbor Embedding reducer.
    
    Characteristics:
    - Slow (iterative, O(n²))
    - Non-deterministic (random initialization)
    - Excellent for: Revealing cluster structure
    - Preserves: Local neighborhood relationships
    - Bad for: Large datasets (>100k points)
    
    Use when: Want to see natural clustering, small-medium datasets
    
    Parameters:
    - perplexity: Effective number of neighbors (5-50, default 30)
    - learning_rate: Step size in optimization (10-1000, default 200)
    - n_iter: Number of iterations (default 1000)
    """

    def __init__(
        self,
        n_components: int = 2,
        perplexity: float = 30.0,
        learning_rate: float = 200.0,
        n_iter: int = 1000,
        random_state: int = 42,
    ):
        """Initialize t-SNE reducer.
        
        Args:
            n_components: Number of components (default: 2)
            perplexity: Perplexity parameter (default: 30)
            learning_rate: Learning rate (default: 200)
            n_iter: Number of iterations (default: 1000)
            random_state: Random seed for reproducibility
        """
        super().__init__()
        self.n_components = n_components
        self.perplexity = perplexity
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.random_state = random_state
        logger.info(
            f"Initialized TSNEReducer with perplexity={perplexity}, "
            f"learning_rate={learning_rate}, n_iter={n_iter}"
        )

    def fit(self, data: np.ndarray) -> None:
        """Fit t-SNE to data.
        
        Note: t-SNE fitting also computes the embedding (fit_transform).
        
        Args:
            data: Array of shape (num_samples, num_features)
            
        Raises:
            ProjectionError: If fitting fails
        """
        if data.shape[0] < 5:
            raise ProjectionError(
                f"t-SNE requires at least 5 samples, got {data.shape[0]}"
            )
        
        # Adjust perplexity if dataset too small
        adjusted_perplexity = min(self.perplexity, (data.shape[0] - 1) / 3)
        
        try:
            logger.info(
                f"Fitting t-SNE on {data.shape[0]} samples, {data.shape[1]} features. "
                f"Adjusted perplexity: {adjusted_perplexity:.1f}"
            )
            start_time = time.time()
            
            self.model = TSNE(
                n_components=self.n_components,
                perplexity=adjusted_perplexity,
                learning_rate=self.learning_rate,
                max_iter=self.n_iter,
                random_state=self.random_state,
                verbose=1,
            )
            # t-SNE only has fit_transform, not separate fit
            self.model.fit(data)
            self.is_fitted = True
            
            elapsed = time.time() - start_time
            logger.info(f"t-SNE fitted in {elapsed:.2f}s")
            
        except Exception as e:
            raise ProjectionError(f"t-SNE fitting failed: {e}")

    def transform(self, data: np.ndarray) -> np.ndarray:
        """Transform data using t-SNE.
        
        Note: t-SNE cannot transform new data. This returns the
        fitted embedding. For new data, must refit entire model.
        
        Args:
            data: Array (must be same as fitted data)
            
        Returns:
            t-SNE embedding
            
        Raises:
            ProjectionError: If model not fitted or transform fails
        """
        if not self.is_fitted or self.model is None:
            raise ProjectionError("Model not fitted. Call fit() first.")
        
        try:
            logger.debug(f"Getting t-SNE embedding")
            return self.model.embedding_
        except Exception as e:
            raise ProjectionError(f"t-SNE transform failed: {e}")

    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        """Fit to data and transform in one call.
        
        Args:
            data: Array of shape (num_samples, num_features)
            
        Returns:
            t-SNE embedding of shape (num_samples, n_components)
            
        Raises:
            ProjectionError: If fitting fails
        """
        self.fit(data)
        return self.transform(data)

    def save(self, path: Path) -> None:
        """Save fitted t-SNE model.
        
        Args:
            path: Path to save model
            
        Raises:
            StorageError: If save fails
        """
        if not self.is_fitted:
            raise StorageError("Cannot save unfitted model")
        self._save_model(self.model, path)

    def load(self, path: Path) -> None:
        """Load fitted t-SNE model.
        
        Args:
            path: Path to model file
            
        Raises:
            StorageError: If load fails
        """
        self.model = self._load_model(path)
        self.is_fitted = True
        logger.info("Loaded t-SNE model")

    def reducer_type(self) -> ReducerType:
        """Get reducer type."""
        return ReducerType.TSNE


# ============================================================================
# UMAP REDUCER
# ============================================================================

class UMAPReducer(BaseReducer):
    """
    Uniform Manifold Approximation and Projection reducer.
    
    Characteristics:
    - Fast (graph-based, O(n log n))
    - Reproducible (with fixed random_state)
    - Non-linear projection
    - Preserves: Global structure + local neighborhoods
    - Good for: Large datasets (handles 1M+ points)
    
    Use when: Need scalable non-linear projection, production use
    
    Parameters:
    - n_neighbors: Size of local neighborhood (5-50, default 15)
    - min_dist: Minimum distance between points (0-0.5, default 0.1)
    - metric: Distance metric ("euclidean", "cosine", default "cosine")
    """

    def __init__(
        self,
        n_components: int = 2,
        n_neighbors: int = 15,
        min_dist: float = 0.1,
        metric: str = "cosine",
        random_state: int = 42,
    ):
        """Initialize UMAP reducer.
        
        Args:
            n_components: Number of components (default: 2)
            n_neighbors: Number of neighbors (default: 15)
            min_dist: Minimum distance (default: 0.1)
            metric: Distance metric (default: "cosine")
            random_state: Random seed for reproducibility
        """
        super().__init__()
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.metric = metric
        self.random_state = random_state
        logger.info(
            f"Initialized UMAPReducer with n_neighbors={n_neighbors}, "
            f"min_dist={min_dist}, metric={metric}"
        )

    def fit(self, data: np.ndarray) -> None:
        """Fit UMAP to data.
        
        Args:
            data: Array of shape (num_samples, num_features)
            
        Raises:
            ProjectionError: If fitting fails
        """
        if data.shape[0] < 5:
            raise ProjectionError(
                f"UMAP requires at least 5 samples, got {data.shape[0]}"
            )
        
        # Adjust n_neighbors if dataset too small
        adjusted_neighbors = min(self.n_neighbors, data.shape[0] - 1)
        
        try:
            logger.info(
                f"Fitting UMAP on {data.shape[0]} samples, {data.shape[1]} features. "
                f"Adjusted n_neighbors: {adjusted_neighbors}"
            )
            start_time = time.time()
            
            self.model = umap.UMAP(
                n_components=self.n_components,
                n_neighbors=adjusted_neighbors,
                min_dist=self.min_dist,
                metric=self.metric,
                random_state=self.random_state,
                verbose=True,
            )
            self.model.fit(data)
            self.is_fitted = True
            
            elapsed = time.time() - start_time
            logger.info(f"UMAP fitted in {elapsed:.2f}s")
            
        except Exception as e:
            raise ProjectionError(f"UMAP fitting failed: {e}")

    def transform(self, data: np.ndarray) -> np.ndarray:
        """Transform data using UMAP.
        
        Unlike t-SNE, UMAP can transform new data points efficiently.
        
        Args:
            data: Array of shape (num_samples, num_features)
            
        Returns:
            Reduced array of shape (num_samples, n_components)
            
        Raises:
            ProjectionError: If model not fitted or transform fails
        """
        if not self.is_fitted or self.model is None:
            raise ProjectionError("Model not fitted. Call fit() first.")
        
        try:
            logger.debug(f"Transforming {data.shape[0]} samples with UMAP")
            return self.model.transform(data)
        except Exception as e:
            raise ProjectionError(f"UMAP transform failed: {e}")

    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        """Fit to data and transform in one call.
        
        Args:
            data: Array of shape (num_samples, num_features)
            
        Returns:
            UMAP embedding of shape (num_samples, n_components)
            
        Raises:
            ProjectionError: If fitting fails
        """
        self.fit(data)
        return self.model.embedding_

    def save(self, path: Path) -> None:
        """Save fitted UMAP model.
        
        Args:
            path: Path to save model
            
        Raises:
            StorageError: If save fails
        """
        if not self.is_fitted:
            raise StorageError("Cannot save unfitted model")
        self._save_model(self.model, path)

    def load(self, path: Path) -> None:
        """Load fitted UMAP model.
        
        Args:
            path: Path to model file
            
        Raises:
            StorageError: If load fails
        """
        self.model = self._load_model(path)
        self.is_fitted = True
        logger.info("Loaded UMAP model")

    def reducer_type(self) -> ReducerType:
        """Get reducer type."""
        return ReducerType.UMAP


# ============================================================================
# REDUCER FACTORY
# ============================================================================

class ReducerFactoryImpl:
    """
    Factory for creating dimensionality reducers.
    
    Design Pattern: Factory Method
    - Centralizes reducer instantiation
    - Enables registration of new reducers
    - Decouples reducer creation from usage
    """

    def __init__(self, config=None):
        """Initialize factory.
        
        Args:
            config: AppConfig instance (default: get_config())
        """
        self.config = config or get_config()
        self._registry = {
            ReducerType.PCA: self._create_pca,
            ReducerType.TSNE: self._create_tsne,
            ReducerType.UMAP: self._create_umap,
        }
        logger.info(f"Initialized ReducerFactory with {len(self._registry)} reducers")

    def _create_pca(self) -> DimensionalityReducer:
        """Create PCA reducer."""
        return PCAReducer(n_components=self.config.reducers.pca_n_components)

    def _create_tsne(self) -> DimensionalityReducer:
        """Create t-SNE reducer."""
        return TSNEReducer(
            n_components=self.config.reducers.tsne_n_components,
            perplexity=self.config.reducers.tsne_perplexity,
            learning_rate=self.config.reducers.tsne_learning_rate,
            n_iter=self.config.reducers.tsne_n_iter,
            random_state=self.config.reducers.tsne_random_state,
        )

    def _create_umap(self) -> DimensionalityReducer:
        """Create UMAP reducer."""
        return UMAPReducer(
            n_components=self.config.reducers.umap_n_components,
            n_neighbors=self.config.reducers.umap_n_neighbors,
            min_dist=self.config.reducers.umap_min_dist,
            metric=self.config.reducers.umap_metric,
            random_state=self.config.reducers.umap_random_state,
        )

    def create(
        self,
        reducer_type: ReducerType,
        perplexity: float | None = None,
        n_neighbors: int | None = None,
        ) -> DimensionalityReducer:
        """Create a dimensionality reducer instance.

    Args:
        reducer_type: Type of reducer.
        perplexity: Optional t-SNE perplexity.
        n_neighbors: Optional UMAP number of neighbors.

    Returns:
        Reducer instance.

    Raises:
        ProjectionError: If reducer type is not supported.
    """

        if reducer_type not in self._registry:
            available = list(self._registry.keys())

            raise ProjectionError(
                f"Reducer type '{reducer_type}' not supported."
                f"Available: {available}"
            )

        logger.info(
            f"Creating reducer: {reducer_type.value}"
    )

        if reducer_type == ReducerType.TSNE:
            return TSNEReducer(
                n_components=self.config.reducers.tsne_n_components,
                perplexity=(
                perplexity
                if perplexity is not None
                else self.config.reducers.tsne_perplexity
            ),
            learning_rate=self.config.reducers.tsne_learning_rate,
            n_iter=self.config.reducers.tsne_n_iter,
            random_state=self.config.reducers.tsne_random_state,
        )

        if reducer_type == ReducerType.UMAP:
            return UMAPReducer(
            n_components=self.config.reducers.umap_n_components,
            n_neighbors=(
                n_neighbors
                if n_neighbors is not None
                else self.config.reducers.umap_n_neighbors
            ),
            min_dist=self.config.reducers.umap_min_dist,
            metric=self.config.reducers.umap_metric,
            random_state=self.config.reducers.umap_random_state,
        )

        factory_func = self._registry[reducer_type]
        return factory_func()

    def get_available_reducers(self) -> list[str]:
        """Get list of available reducer types.
        
        Returns:
            List of reducer type values
        """
        return [r.value for r in self._registry.keys()]

    def is_reducer_available(self, reducer_type: ReducerType) -> bool:
        """Check if reducer type is available.
        
        Args:
            reducer_type: Reducer type
            
        Returns:
            True if available
        """
        return reducer_type in self._registry