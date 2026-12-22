"""Abstract base interface for OCR backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable

from PIL import Image

from ..models import OCRResult


class OCRBackend(ABC):
    """Common interface for pluggable OCR engines."""

    name: str = "base"

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the engine runtime is ready to run."""

    @abstractmethod
    def available_languages(self) -> set[str]:
        """Return the set of engine-native language packs currently installed."""

    @abstractmethod
    def unavailable_reason(self) -> str | None:
        """Return a human-readable setup hint when unavailable."""

    @abstractmethod
    def recognize(
        self,
        image: Image.Image,
        languages: Iterable[str],
        preprocess: bool = True,
        strip_headers_footers: bool = False,
        highlight_bold: bool = True,
    ) -> OCRResult:
        """Perform OCR on a PIL image and return extracted text + metadata."""
