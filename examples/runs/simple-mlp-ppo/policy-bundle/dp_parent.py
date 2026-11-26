"""Interpolate all public booked-arrival coordinates for fast and medium stores."""

import json
from pathlib import Path

from .v5_store_base import DynamicStorePolicy as BaseDynamicStorePolicy
from .v5_store_interpolation import InterpolatedStorePolicy


class DynamicStorePolicy(InterpolatedStorePolicy):
    """Use continuous state and representative-mean interpolation on fast tables."""

    def __init__(self, directory: Path) -> None:
        """Load the unchanged native-model table and frozen interpolation options."""
        BaseDynamicStorePolicy.__init__(self, directory)
        self.interpolation_settings = json.loads(
            (directory / "v5-store.json").read_text()
        )


def load_policy(directory: Path) -> DynamicStorePolicy:
    """Reconstruct a complete fast-store interpolation policy from local files."""
    return DynamicStorePolicy(directory)
