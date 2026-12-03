"""
=========================================================
Repository Factory

Creates repository instances.

Author : Lipakshi Maurya
=========================================================
"""

from .cifar10 import CIFAR10Repository
from .caltech256 import Caltech256Repository
from .folder import FolderRepository


class RepositoryFactory:

    @staticmethod
    def create(name: str, **kwargs):

        name = name.lower()

        if name == "cifar10":
            return CIFAR10Repository(**kwargs)

        elif name == "caltech256":
            return Caltech256Repository(**kwargs)

        elif name == "folder":
            return FolderRepository(**kwargs)

        raise ValueError(f"Unknown repository: {name}")