"""Data models shared across the analyzer, extractor, CLI, and web API."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any


class LanguageCode(str, Enum):
    ENG = "eng"
    HIN = "hin"
    SAN = "san"
    SAN_IAST = "san_iast"


class DocumentType(str, Enum):
    DIRECT = "direct"
    SCANNED = "scanned"
    HYBRID = "hybrid"
    EMPTY = "empty"


class ExtractionMode(str, Enum):
    AUTO = "auto"
    DIRECT = "direct"
    OCR = "ocr"


class OCRBackendType(str, Enum):
    AUTO = "auto"
    TESSERACT = "tesseract"
    EASYOCR = "easyocr"


class PageMethod(str, Enum):
    DIRECT = "direct"
    OCR = "ocr"
    EMPTY = "empty"
    ERROR = "error"


@dataclass
class PageInspection:
    page_number: int  # 1-indexed
    char_count: int
    printable_ratio: float
    image_coverage: float
    has_direct_text: bool
    is_garbled: bool
    detected_languages: list[str] = field(default_factory=list)
    snippet: str = ""
    ocr_probe_used: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LanguageDetectionResult:
    languages: list[str]
    confidence: float  # 0.0 to 1.0
    script_shares: dict[str, float] = field(default_factory=dict)
    iast_diacritic_count: int = 0
    devanagari_char_count: int = 0
    latin_char_count: int = 0
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DocumentAnalysis:
    file_path: str
    file_name: str
    file_size_bytes: int
    total_pages: int
    sampled_pages: list[int]
    doc_type: DocumentType
    recommended_mode: ExtractionMode
    detected_languages: list[str]
    language_confidence: float
    language_rationale: str
    sample_snippet: str
    page_samples: list[PageInspection] = field(default_factory=list)
    ocr_probe_used: bool = False
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["doc_type"] = self.doc_type.value
        data["recommended_mode"] = self.recommended_mode.value
        return data


@dataclass
class OCRResult:
    text: str
    confidence: float | None  # 0.0 to 100.0
    engine: str
    language_codes: str
    warnings: list[str] = field(default_factory=list)
    stripped_hf_count: int = 0
    bold_paragraph_count: int = 0


@dataclass
class ExtractionOptions:
    pdf_path: str
    output_path: str
    languages: list[str] = field(default_factory=lambda: [LanguageCode.ENG.value])
    start_page: int = 1
    end_page: int | None = None
    mode: ExtractionMode = ExtractionMode.AUTO
    backend: OCRBackendType = OCRBackendType.AUTO
    dpi: int = 300
    include_page_markers: bool = True
    include_header: bool = False
    strip_headers_footers: bool | None = None  # None = auto (True when include_header is False)
    highlight_bold: bool = True
    append: bool = False
    preprocess_images: bool = True
    min_direct_chars: int = 40
    min_printable_ratio: float = 0.72
    cleanup_whitespace: bool = True

    def should_strip_headers_footers(self) -> bool:
        if self.strip_headers_footers is not None:
            return self.strip_headers_footers
        return not self.include_header


@dataclass
class PageResult:
    page_number: int
    method: PageMethod
    text: str
    char_count: int
    word_count: int
    ocr_confidence: float | None = None
    engine: str | None = None
    language_codes: str | None = None
    duration_seconds: float = 0.0
    warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["method"] = self.method.value
        return data


@dataclass
class ProgressEvent:
    page_number: int
    completed_pages: int
    total_pages: int
    percent: float
    method: str
    elapsed_seconds: float
    avg_seconds_per_page: float
    eta_seconds: float | None
    total_words: int
    total_chars: int
    direct_pages: int
    ocr_pages: int
    empty_pages: int
    error_pages: int
    avg_ocr_confidence: float | None
    message: str
    done: bool = False
    cancelled: bool = False
    output_path: str | None = None
    warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExtractionSummary:
    pdf_path: str
    output_path: str
    start_page: int
    end_page: int
    total_pages_in_range: int
    completed_pages: int
    direct_pages: int
    ocr_pages: int
    empty_pages: int
    error_pages: int
    total_words: int
    total_chars: int
    avg_ocr_confidence: float | None
    elapsed_seconds: float
    cancelled: bool
    languages: list[str]
    mode: str
    backend_used: str | None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
