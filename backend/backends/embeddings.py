"""
Embedding models implementation.

This module provides:
1. CLIPEmbeddingModel - Implementation for OpenAI CLIP models
2. EmbeddingModelFactory - Factory for creating embedding models

Design Pattern: Strategy + Factory
- BaseEmbeddingModel is the interface
- CLIPEmbeddingModel is one concrete implementation
- Future implementations (DINOv2, SigLIP) follow same interface
- Factory creates models by ID without tight coupling

All models follow identical interface for swappability.
"""

import logging
from pathlib import Path
from typing import Optional, Sequence, Any
import time

import numpy as np
import torch
from PIL import Image
import open_clip

from backends.config import get_config
from backends.core import (
    BaseEmbeddingModel,
    EmbeddingModelFactory,
    InvalidImageError,
    EmbeddingGenerationError,
    ModelNotFoundError,
)

logger = logging.getLogger(__name__)


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_device(device_str: Optional[str] = None) -> torch.device:
    """Get the appropriate PyTorch device.
    
    Args:
        device_str: Device string ("cpu", "cuda", "mps"). 
                   If None, uses config default.
    
    Returns:
        torch.device object
    """
    if device_str is None:
        device_str = get_config().processing.device
    
    if device_str == "cuda":
        if not torch.cuda.is_available():
            logger.warning("CUDA requested but not available, using CPU")
            return torch.device("cpu")
        return torch.device("cuda")
    
    elif device_str == "mps":
        if not torch.backends.mps.is_available():
            logger.warning("MPS requested but not available, using CPU")
            return torch.device("cpu")
        return torch.device("mps")
    
    return torch.device("cpu")


def load_image_to_tensor(
    image_path: Path,
    target_size: tuple = (224, 224),
) -> torch.Tensor:
    """Load and preprocess image for model input.
    
    Args:
        image_path: Path to image file
        target_size: Target image size (H, W)
        
    Returns:
        Preprocessed image tensor
        
    Raises:
        InvalidImageError: If image cannot be loaded/processed
    """
    try:
        image = Image.open(image_path).convert("RGB")
        image = image.resize(target_size, Image.Resampling.LANCZOS)
        image_np = np.array(image)
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).float() / 255.0
        return image_tensor
    except Exception as e:
        raise InvalidImageError(f"Failed to load image {image_path}: {e}")


def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """Normalize embeddings to unit length (L2 norm).
    
    Args:
        embeddings: Array of shape (num_samples, dim)
        
    Returns:
        Normalized embeddings of same shape
    """
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1  # Avoid division by zero
    return embeddings / norms


# ============================================================================
# CLIP EMBEDDING MODEL
# ============================================================================

class CLIPEmbeddingModel(BaseEmbeddingModel):
    """
    CLIP embedding model using open-clip library.
    
    Supports:
    - ViT-B/32 (512D embeddings)
    - ViT-B/16 (512D embeddings)
    - Other variants through open_clip
    
    This model generates embeddings for images using CLIP's visual encoder.
    Embeddings are normalized to unit length for cosine similarity.
    """

    def __init__(
        self,
        model_id: str,
        pretrained: str = "openai",
        device: Optional[str] = None,
        normalize: bool = True,
    ):
        """Initialize CLIP embedding model.
        
        Args:
            model_id: Model identifier (e.g., "clip_vitb32", "clip_vitb16")
            pretrained: Pretrained weights source (default: "openai")
            device: Device to use ("cpu", "cuda", "mps")
            normalize: Whether to L2-normalize embeddings
        """
        self._model_id = model_id
        self._pretrained = pretrained
        self._normalize = normalize
        self._device = get_device(device)
        
        self.model = None
        self.transform = None
        self._embedding_dim = None
        
        logger.info(
            f"Initialized CLIPEmbeddingModel {model_id} "
            f"on device {self._device}"
        )
    def _get_model_info(self) -> tuple[str, str]:
        """
        Get OpenCLIP model name and pretrained weights.
        """

        model_map = {
            "clip_vitb32": ("ViT-B-32", "openai"),
            "clip_vitb16": ("ViT-B-16", "openai"),
        }

        if self._model_id not in model_map:
            raise ModelNotFoundError(
                f"Unsupported model: {self._model_id}"
            )

        return model_map[self._model_id]
    
    def load_model(self) -> None:
        """Load the CLIP model into memory.
        
        Raises:
            EmbeddingGenerationError: If model loading fails
        """
        if self.model is not None:
            logger.debug(f"Model {self._model_id} already loaded")
            return
        
        try:
            model_name, pretrained = self._get_model_info()
            
            logger.info(f"Loading {self._model_id} from open_clip...")
            start_time = time.time()
            
            # Load model and preprocessing function
            self.model, _, self.transform = open_clip.create_model_and_transforms(
                model_name,
                pretrained=pretrained,
                device=self._device,
            )
            
            # Get embedding dimension
            self._embedding_dim = self.model.visual.output_dim
            
            # Set to eval mode for inference
            self.model.eval()
            
            elapsed = time.time() - start_time
            logger.info(
                f"Loaded {self._model_id} in {elapsed:.2f}s. "
                f"Embedding dim: {self._embedding_dim}"
            )
            
        except ModelNotFoundError:
            raise
        except Exception as e:
            raise EmbeddingGenerationError(f"Failed to load model: {e}")

    def unload_model(self) -> None:
        """Unload model from memory to free resources."""
        if self.model is not None:
            self.model = None
            self.transform = None
            logger.info(f"Unloaded model {self._model_id}")
            
            # Clear CUDA cache if using GPU
            if self._device.type == "cuda":
                torch.cuda.empty_cache()
    
    def preprocess(self, image_path: Path) -> torch.Tensor:
        """
        Preprocess image for CLIP model.
        """

        if self.transform is None:
            raise EmbeddingGenerationError(
                "Model not loaded. Call load_model() first."
            )

        try:
            image = Image.open(image_path).convert("RGB")
            return self.transform(image)

        except Exception as e:
            raise InvalidImageError(f"Failed to preprocess image: {e}")
    
    def generate_embedding(self, image_path: Path) -> np.ndarray:
        """Generate embedding for a single image.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Embedding vector of shape (embedding_dimension,)
            
        Raises:
            InvalidImageError: If image cannot be loaded
            EmbeddingGenerationError: If embedding generation fails
        """
        if self.model is None:
            raise EmbeddingGenerationError("Model not loaded. Call load_model() first.")
        
        try:
            # Preprocess image
            image_tensor = self.preprocess(image_path)
            
            # Add batch dimension
            image_batch = image_tensor.unsqueeze(0).to(self._device)
            
            # Generate embedding
            with torch.no_grad():
                embedding = self.model.encode_image(image_batch)
            
            # Convert to numpy and normalize
            embedding_np = embedding.cpu().numpy()[0]
            
            if self._normalize:
                embedding_np = normalize_embeddings(embedding_np.reshape(1, -1))[0]
            
            return embedding_np
            
        except InvalidImageError:
            raise
        except Exception as e:
            raise EmbeddingGenerationError(
                f"Failed to generate embedding: {e}"
            )

    def batch_generate(
        self,
        image_paths: Sequence[Path],
        batch_size: int = 32,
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
        if self.model is None:
            raise EmbeddingGenerationError("Model not loaded. Call load_model() first.")
        
        image_paths_list = list(image_paths)
        num_images = len(image_paths_list)
        
        if num_images == 0:
            return np.array([]).reshape(0, self._embedding_dim)
        
        all_embeddings = []
        failed_indices = []
        
        try:
            for batch_start in range(0, num_images, batch_size):
                batch_end = min(batch_start + batch_size, num_images)
                batch_paths = image_paths_list[batch_start:batch_end]
                
                # Preprocess batch
                batch_tensors = []
                valid_paths = []
                
                for path in batch_paths:
                    try:
                        tensor = self.preprocess(path)
                        batch_tensors.append(tensor)
                        valid_paths.append(path)
                    except InvalidImageError as e:
                        logger.warning(f"Skipping invalid image: {path}")
                        failed_indices.append(batch_start + len(valid_paths))
                
                if not batch_tensors:
                    continue
                
                # Stack and move to device
                batch = torch.stack(batch_tensors).to(self._device)
                
                # Generate embeddings
                with torch.no_grad():
                    embeddings = self.model.encode_image(batch)
                
                # Convert to numpy
                embeddings_np = embeddings.cpu().numpy()
                
                # Normalize if needed
                if self._normalize:
                    embeddings_np = normalize_embeddings(embeddings_np)
                
                all_embeddings.append(embeddings_np)
                
                logger.debug(
                    f"Processed batch {batch_start//batch_size + 1} "
                    f"({batch_end}/{num_images})"
                )
            
            # Concatenate all batches
            result = np.vstack(all_embeddings) if all_embeddings else np.array([])
            
            if failed_indices:
                logger.warning(
                    f"Failed to process {len(failed_indices)} images"
                )
            
            return result
            
        except Exception as e:
            raise EmbeddingGenerationError(
                f"Failed to generate batch embeddings: {e}"
            )

    def embedding_dimension(self) -> int:
        """Get the embedding dimension for this model.
        
        Returns:
            Dimension of embedding vectors
            
        Raises:
            EmbeddingGenerationError: If model not loaded
        """
        if self._embedding_dim is None:
            raise EmbeddingGenerationError("Model not loaded. Call load_model() first.")
        return self._embedding_dim

    def model_id(self) -> str:
        """Get unique identifier for this model.
        
        Returns:
            Model ID (e.g., 'clip_vitb32')
        """
        return self._model_id


# ============================================================================
# EMBEDDING MODEL FACTORY
# ============================================================================

class EmbeddingModelFactoryImpl(EmbeddingModelFactory):
    """
    Factory for creating embedding models.
    
    Design Pattern: Factory Method
    - Centralizes model creation logic
    - Enables registration of new models
    - Decouples model instantiation from usage
    """

    def __init__(self):
        """Initialize factory."""
        self._config = get_config()
        self._registry = {
            "clip_vitb32": self._create_clip_vitb32,
            "clip_vitb16": self._create_clip_vitb16,
            # Future models:
            # "dinov2_vitb14": self._create_dinov2_vitb14,
            # "siglip_vitb16": self._create_siglip_vitb16,
        }
        logger.info(f"Initialized EmbeddingModelFactory with {len(self._registry)} models")

    def _create_clip_vitb32(self) -> BaseEmbeddingModel:
        """Create CLIP ViT-B/32 model."""
        return CLIPEmbeddingModel(
            model_id="clip_vitb32",
            device=self._config.processing.device,
        )

    def _create_clip_vitb16(self) -> BaseEmbeddingModel:
        """Create CLIP ViT-B/16 model."""
        return CLIPEmbeddingModel(
            model_id="clip_vitb16",
            device=self._config.processing.device,
        )

    def create(self, model_id: str) -> BaseEmbeddingModel:
        """Create an embedding model instance.
        
        Args:
            model_id: Model identifier
            
        Returns:
            Embedding model instance
            
        Raises:
            ModelNotFoundError: If model not found in registry
        """
        if model_id not in self._registry:
            available = list(self._registry.keys())
            raise ModelNotFoundError(
                f"Model '{model_id}' not found. "
                f"Available models: {available}"
            )
        
        logger.info(f"Creating model: {model_id}")
        model = self._registry[model_id]()
        return model

    def register_model(
        self,
        model_id: str,
        factory_func,
    ) -> None:
        """Register a new model in the factory.
        
        This allows extending the system without modifying factory code.
        
        Args:
            model_id: Model identifier
            factory_func: Callable that returns BaseEmbeddingModel
        """
        self._registry[model_id] = factory_func
        logger.info(f"Registered model: {model_id}")

    def get_available_models(self) -> list[str]:
        """Get list of available model IDs.
        
        Returns:
            List of model identifiers
        """
        return list(self._registry.keys())

    def is_model_available(self, model_id: str) -> bool:
        """Check if model is available.
        
        Args:
            model_id: Model identifier
            
        Returns:
            True if model is registered
        """
        return model_id in self._registry


# ============================================================================
# CACHED MODEL POOL (Optional - for performance)
# ============================================================================

class EmbeddingModelPool:
    """
    Model pool for caching loaded models.
    
    Since model loading is expensive (1-2 seconds), this pool caches
    loaded models to avoid reloading on every request.
    
    Usage:
        pool = EmbeddingModelPool()
        model = pool.get_model("clip_vitb32")  # Loads if not cached
        model = pool.get_model("clip_vitb32")  # Returns cached instance
    """

    def __init__(self):
        """Initialize model pool."""
        self._pool = {}
        self._factory = EmbeddingModelFactoryImpl()
        logger.info("Initialized EmbeddingModelPool")

    def get_model(self, model_id: str) -> BaseEmbeddingModel:
        """Get or create a model instance.
        
        Args:
            model_id: Model identifier
            
        Returns:
            Loaded embedding model
            
        Raises:
            ModelNotFoundError: If model not found
            EmbeddingGenerationError: If loading fails
        """
        if model_id in self._pool:
            logger.debug(f"Returning cached model: {model_id}")
            return self._pool[model_id]
        
        logger.info(f"Creating and loading model: {model_id}")
        model = self._factory.create(model_id)
        model.load_model()
        self._pool[model_id] = model
        return model

    def unload_model(self, model_id: str) -> None:
        """Unload a model from the pool.
        
        Args:
            model_id: Model identifier
        """
        if model_id in self._pool:
            self._pool[model_id].unload_model()
            del self._pool[model_id]
            logger.info(f"Unloaded model: {model_id}")

    def unload_all(self) -> None:
        """Unload all models in the pool."""
        for model_id in list(self._pool.keys()):
            self.unload_model(model_id)
        logger.info("Unloaded all models")

    def get_loaded_models(self) -> list[str]:
        """Get list of currently loaded models.
        
        Returns:
            List of model IDs
        """
        return list(self._pool.keys())