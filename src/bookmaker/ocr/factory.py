"""Backend registry and diagnostics for OCR engines."""

from __future__ import annotations

from typing import Any

from ..languages import list_language_profiles
from ..models import OCRBackendType
from .base import OCRBackend
from .easyocr_backend import EasyOCRBackend
from .tesseract_backend import TesseractBackend


def list_backends() -> dict[str, OCRBackend]:
    return {
        OCRBackendType.TESSERACT.value: TesseractBackend(),
        OCRBackendType.EASYOCR.value: EasyOCRBackend(),
    }


def get_backend(requested: OCRBackendType | str = OCRBackendType.AUTO) -> OCRBackend | None:
    """Resolve an OCR backend by preference; returns None if no backend is available."""
    req = requested.value if isinstance(requested, OCRBackendType) else str(requested).lower()
    backends = list_backends()

    if req == OCRBackendType.AUTO.value:
        for key in (OCRBackendType.TESSERACT.value, OCRBackendType.EASYOCR.value):
            if backends[key].is_available():
                return backends[key]
        return None

    backend = backends.get(req)
    if backend is None:
        raise ValueError(f"Unknown OCR backend '{req}'. Choose from: auto, tesseract, easyocr.")
    return backend


def get_system_ocr_status() -> dict[str, Any]:
    """Return a JSON-serializable summary of OCR readiness."""
    tess = TesseractBackend()
    easy = EasyOCRBackend()
    active = get_backend(OCRBackendType.AUTO)

    return {
        "any_ocr_available": active is not None,
        "recommended_backend": active.name if active else None,
        "supported_languages": list_language_profiles(),
        "backends": {
            "tesseract": {
                "available": tess.is_available(),
                "command_path": tess.command_path,
                "tessdata_dir": str(tess.tessdata_dir) if tess.tessdata_dir else None,
                "installed_languages": sorted(tess.available_languages()),
                "setup_hint": tess.unavailable_reason(),
            },
            "easyocr": {
                "available": easy.is_available(),
                "installed_languages": sorted(easy.available_languages()),
                "setup_hint": easy.unavailable_reason(),
            },
        },
    }
