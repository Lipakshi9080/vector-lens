"""
=========================================================
Semantic Image Retrieval Explorer

Module : backends/storage/base_store.py

Description:
Base storage class providing common filesystem utilities
for all storage repositories.

Responsibilities
----------------
• Create storage directories
• Validate filesystem paths
• Prevent path traversal attacks

Author : Lipakshi Maurya
=========================================================
"""

from pathlib import Path
import logging

from backends.core import StorageError

logger = logging.getLogger(__name__)


class BaseStore:
    """
    Base class for all storage repositories.
    """

    def __init__(self, base_path: Path):
        """
        Initialize the storage repository.

        Parameters
        ----------
        base_path : Path
            Directory where files will be stored.
        """

        self.base_path = Path(base_path)

        try:
            self.base_path.mkdir(parents=True, exist_ok=True)
            logger.debug(f"Initialized store at {self.base_path}")

        except Exception as exc:
            raise StorageError(
                f"Failed to initialize store at "
                f"{self.base_path}: {exc}"
            ) from exc

    def _validate_path(self, path: Path) -> Path:
        """
        Ensure the given path remains inside the
        configured storage directory.

        Parameters
        ----------
        path : Path
            Relative path.

        Returns
        -------
        Path
            Safe absolute path.

        Raises
        ------
        StorageError
            If path traversal is detected.
        """

        resolved = (self.base_path / path).resolve()

        if not str(resolved).startswith(str(self.base_path.resolve())):
            raise StorageError(
                f"Path traversal detected: {path}"
            )

        return resolved