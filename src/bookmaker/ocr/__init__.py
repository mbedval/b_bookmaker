"""Pluggable OCR backend package."""

from .base import OCRBackend
from .factory import get_backend, get_system_ocr_status, list_backends

__all__ = ["OCRBackend", "get_backend", "get_system_ocr_status", "list_backends"]
