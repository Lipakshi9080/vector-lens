"""
=========================================================
Repository Package

Module : backends/repository/__init__.py

Description:
Exports all available image repositories.

Author : Lipakshi Maurya
=========================================================
"""

from .base import BaseRepository
from .cifar10 import CIFAR10Repository
from .caltech256 import Caltech256Repository
from .folder import FolderRepository
from .factory import RepositoryFactory

__all__ = [
    "BaseRepository",
    "CIFAR10Repository",
    "Caltech256Repository",
    "FolderRepository",
    "RepositoryFactory",
]