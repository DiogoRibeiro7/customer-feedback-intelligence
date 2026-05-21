"""Project configuration helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectConfig:
    """Central project paths.

    Attributes:
        project_root: Root folder of the repository.
        data_dir: Base data folder.
        raw_data_dir: Folder containing raw datasets.
        processed_data_dir: Folder containing processed datasets.
        labels_dir: Folder containing manually labelled data.
    """

    project_root: Path = Path(".")
    data_dir: Path = Path("data")
    raw_data_dir: Path = Path("data/raw")
    processed_data_dir: Path = Path("data/processed")
    labels_dir: Path = Path("data/labels")

    def ensure_directories(self) -> None:
        """Create the expected data directories if they do not exist."""
        for directory in [
            self.data_dir,
            self.raw_data_dir,
            self.processed_data_dir,
            self.labels_dir,
        ]:
            directory.mkdir(parents=True, exist_ok=True)
