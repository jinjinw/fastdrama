from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from shortdrama_pipeline.core.models import StoryPlan


@dataclass(slots=True)
class AssetResult:
    path: Path
    provider: str
    kind: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "provider": self.provider,
            "kind": self.kind,
            "metadata": self.metadata,
        }


class PlannerProvider(ABC):
    @abstractmethod
    def create_plan(self, request: str, options: dict[str, Any] | None = None) -> StoryPlan:
        raise NotImplementedError


class ImageProvider(ABC):
    @staticmethod
    def validate_edit_reference(reference_images: list[Path], metadata: dict[str, Any] | None) -> None:
        """An edit must never silently become generation without its base image."""
        edit_base = (metadata or {}).get("local_edit_base_path")
        if edit_base and Path(edit_base).resolve() not in {Path(path).resolve() for path in reference_images}:
            raise ValueError("Image edit base is missing from the transmitted reference images")

    @abstractmethod
    def generate(
        self,
        prompt: str,
        output_path: Path,
        *,
        aspect_ratio: str,
        negative_prompt: str = "",
        reference_images: list[Path] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult:
        raise NotImplementedError


class TTSProvider(ABC):
    @abstractmethod
    def synthesize(
        self,
        text: str,
        output_path: Path,
        *,
        speaker: str,
        voice: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult:
        raise NotImplementedError


class I2VProvider(ABC):
    supports_prompt_prefetch = False
    postprocess_native_subtitles = False

    @abstractmethod
    def generate(
        self,
        image_path: Path,
        output_path: Path,
        *,
        prompt: str,
        duration_seconds: float,
        audio_paths: list[Path] | None = None,
        reference_images: list[Path] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult:
        raise NotImplementedError


class VideoJoiner(ABC):
    @abstractmethod
    def concat(
        self,
        video_paths: list[Path],
        output_path: Path,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult:
        raise NotImplementedError

