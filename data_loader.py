"""
data_loader.py
--------------
Loads synchronized ego/exo video pairs from the dataset directory.

Expected directory structure:
    data/
        sample_1/
            ego.mp4
            exo.mp4
        sample_2/
            ego.mp4
            exo.mp4
"""

import os
import logging
from pathlib import Path
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)


class VideoSample:
    """Represents a single synchronized ego/exo video pair."""

    def __init__(self, sample_id: str, ego_path: str, exo_path: str, metadata: Optional[Dict] = None):
        self.id = sample_id
        self.ego_path = ego_path
        self.exo_path = exo_path
        self.metadata = metadata or {}

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "ego_path": self.ego_path,
            "exo_path": self.exo_path,
            "metadata": self.metadata,
        }

    def __repr__(self) -> str:
        return f"VideoSample(id={self.id!r}, ego={self.ego_path!r}, exo={self.exo_path!r})"


class DataLoader:
    """
    Scans a root data directory and returns structured VideoSample objects.

    Args:
        data_dir: Path to the root directory containing sample subdirectories.
        ego_filename: Filename to look for as the egocentric video (default: 'ego.mp4').
        exo_filename: Filename to look for as the exocentric video (default: 'exo.mp4').
        sample_ids: Optional list of specific sample IDs to load. Loads all if None.
    """

    EGO_DEFAULT = "ego.mp4"
    EXO_DEFAULT = "exo.mp4"

    def __init__(
        self,
        data_dir: str,
        ego_filename: str = EGO_DEFAULT,
        exo_filename: str = EXO_DEFAULT,
        sample_ids: Optional[List[str]] = None,
    ):
        self.data_dir = Path(data_dir)
        self.ego_filename = ego_filename
        self.exo_filename = exo_filename
        self.sample_ids = set(sample_ids) if sample_ids else None

        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")

    def load(self) -> List[VideoSample]:
        """
        Scan the data directory and return a list of valid VideoSample objects.

        Returns:
            List of VideoSample objects with validated paths.

        Raises:
            FileNotFoundError: If the root data directory does not exist.
        """
        samples: List[VideoSample] = []
        skipped = 0

        subdirs = sorted(
            [d for d in self.data_dir.iterdir() if d.is_dir()],
            key=lambda x: x.name,
        )

        if not subdirs:
            logger.warning("No subdirectories found in %s", self.data_dir)
            return samples

        for subdir in subdirs:
            sample_id = subdir.name

            # Filter by explicit sample IDs if provided
            if self.sample_ids and sample_id not in self.sample_ids:
                continue

            ego_path = subdir / self.ego_filename
            exo_path = subdir / self.exo_filename

            missing = []
            if not ego_path.exists():
                missing.append(f"ego ({self.ego_filename})")
            if not exo_path.exists():
                missing.append(f"exo ({self.exo_filename})")

            if missing:
                logger.warning(
                    "Skipping sample '%s': missing %s",
                    sample_id,
                    " and ".join(missing),
                )
                skipped += 1
                continue

            sample = VideoSample(
                sample_id=sample_id,
                ego_path=str(ego_path.resolve()),
                exo_path=str(exo_path.resolve()),
            )
            samples.append(sample)
            logger.debug("Loaded sample: %s", sample)

        logger.info(
            "DataLoader: loaded %d samples, skipped %d from '%s'",
            len(samples),
            skipped,
            self.data_dir,
        )
        return samples

    def __repr__(self) -> str:
        return f"DataLoader(data_dir={str(self.data_dir)!r})"
