"""PDF inspection, direct-vs-scanned detection, and language analysis."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Iterable

import pymupdf as fitz  # PyMuPDF
from PIL import Image

from .languages import detect_languages_from_text
from .models import (
    DocumentAnalysis,
    DocumentType,
    ExtractionMode,
    LanguageCode,
    OCRBackendType,
    PageInspection,
)
from .ocr.base import OCRBackend
from .ocr.factory import get_backend


def choose_sample_pages(total_pages: int, max_samples: int = 5) -> list[int]:
    """Select representative 1-indexed pages (early + middle) for fast inspection."""
    if total_pages <= 0:
        return []
    if total_pages <= max_samples:
        return list(range(1, total_pages + 1))

    candidates = [1, 2, 3]
    if max_samples >= 4:
        candidates.append(max(4, total_pages // 2))
    if max_samples >= 5:
        candidates.append(max(4, int(total_pages * 0.75)))
    # Ensure uniqueness while preserving sorted order
    return sorted({p for p in candidates if 1 <= p <= total_pages})[:max_samples]


def compute_image_coverage(page: fitz.Page) -> float:
    """Estimate fraction of page area covered by embedded images (0.0 to 1.0)."""
    page_rect = page.rect
    page_area = float(page_rect.width * page_rect.height)
    if page_area <= 0:
        return 0.0

    # Union-ish conservative cap using clipped image bounding boxes
    covered_area = 0.0
    try:
        infos = page.get_image_info(xrefs=False)
        for info in infos:
            bbox = info.get("bbox")
            if not bbox:
                continue
            r = fitz.Rect(bbox) & page_rect
            if not r.is_empty:
                covered_area += float(r.width * r.height)
    except Exception:
        # Fallback if image metadata fails on malformed PDF
        if page.get_images(full=False):
            return 0.5
    return round(min(covered_area / page_area, 1.0), 3)


def assess_text_quality(text: str) -> tuple[int, float, bool]:
    """Return (non_ws_chars, printable_ratio, is_garbled)."""
    stripped = text.strip()
    if not stripped:
        return 0, 0.0, False

    non_ws = [ch for ch in stripped if not ch.isspace()]
    if not non_ws:
        return 0, 0.0, False

    char_count = len(non_ws)
    bad_count = 0
    for ch in non_ws:
        cp = ord(ch)
        # Replacement character, control chars, or private-use area (common in broken legacy fonts)
        if ch == "\ufffd" or cp < 0x20 or (0xE000 <= cp <= 0xF8FF):
            bad_count += 1

    printable_ratio = (char_count - bad_count) / char_count
    is_garbled = printable_ratio < 0.72
    return char_count, round(printable_ratio, 3), is_garbled


def inspect_page(
    page: fitz.Page,
    page_number: int,
    min_direct_chars: int = 40,
    min_printable_ratio: float = 0.72,
) -> tuple[PageInspection, str]:
    """Inspect a single page and decide if direct text is usable."""
    raw_text = page.get_text("text") or ""
    char_count, printable_ratio, is_garbled = assess_text_quality(raw_text)
    image_coverage = compute_image_coverage(page)

    if char_count == 0 and image_coverage < 0.05:
        has_direct = False
        reason = "Blank or vector-only page"
    elif is_garbled or (char_count > 0 and printable_ratio < min_printable_ratio):
        has_direct = False
        reason = f"Embedded text appears garbled/legacy-encoded (printable={printable_ratio:.0%})"
    elif char_count < min_direct_chars and image_coverage >= 0.25:
        has_direct = False
        reason = f"Low direct text ({char_count} chars) with large image ({image_coverage:.0%} area)"
    elif char_count < min_direct_chars:
        has_direct = char_count > 0 and image_coverage < 0.1
        reason = f"Short direct text ({char_count} chars)" if has_direct else "Insufficient direct text"
    else:
        has_direct = True
        reason = f"Direct text available ({char_count} chars, printable={printable_ratio:.0%})"

    snippet = " ".join(raw_text.split())[:240]
    langs = detect_languages_from_text(raw_text).languages if has_direct and char_count >= 20 else []

    inspection = PageInspection(
        page_number=page_number,
        char_count=char_count,
        printable_ratio=printable_ratio,
        image_coverage=image_coverage,
        has_direct_text=has_direct,
        is_garbled=is_garbled,
        detected_languages=langs,
        snippet=snippet,
        reason=reason,
    )
    return inspection, raw_text


def render_page_image(page: fitz.Page, dpi: int = 300) -> Image.Image:
    """Render a PyMuPDF page to a PIL RGB Image at the specified DPI."""
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    return Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")


def _probe_ocr_languages(
    doc: fitz.Document,
    scanned_page_nums: list[int],
    backend: OCRBackend,
    max_probe_pages: int = 2,
) -> tuple[str, list[int], list[str]]:
    """Run a quick low-DPI OCR probe on scanned pages to detect script/language."""
    warnings: list[str] = []
    avail = backend.available_languages()
    probe_langs: list[str] = []
    if backend.name == "tesseract":
        if "san" in avail:
            probe_langs.append(LanguageCode.SAN.value)
        elif "hin" in avail:
            probe_langs.append(LanguageCode.HIN.value)
        if "lat" in avail:
            probe_langs.append(LanguageCode.SAN_IAST.value)
        elif "eng" in avail:
            probe_langs.append(LanguageCode.ENG.value)
        if not probe_langs:
            probe_langs = [LanguageCode.ENG.value]
    else:
        probe_langs = [LanguageCode.ENG.value, LanguageCode.HIN.value]

    texts: list[str] = []
    probed: list[int] = []
    for pnum in scanned_page_nums[:max_probe_pages]:
        try:
            page = doc[pnum - 1]
            img = render_page_image(page, dpi=150)
            res = backend.recognize(img, probe_langs, preprocess=True)
            if res.text.strip():
                texts.append(res.text)
                probed.append(pnum)
            warnings.extend(res.warnings)
        except Exception as exc:
            warnings.append(f"Probe OCR failed on page {pnum}: {exc}")

    return "\n\n".join(texts), probed, list(dict.fromkeys(warnings))


def analyze_pdf(
    pdf_path: str | Path,
    max_samples: int = 5,
    min_direct_chars: int = 40,
    min_printable_ratio: float = 0.72,
    probe_ocr_if_scanned: bool = True,
    backend_override: OCRBackend | None = None,
    backend_preference: OCRBackendType | str = OCRBackendType.AUTO,
) -> DocumentAnalysis:
    """Analyze a PDF file or a folder of page images to detect mode, language, and preview."""
    path = Path(pdf_path).expanduser().resolve()
    if path.is_dir():
        from .image_sources import analyze_image_folder

        return analyze_image_folder(
            path,
            max_samples=max_samples,
            probe_ocr=probe_ocr_if_scanned,
            backend_override=backend_override,
            backend_preference=backend_preference,
        )
    if not path.is_file():
        raise FileNotFoundError(f"PDF file or image folder not found: {path}")

    doc = fitz.open(str(path))
    warnings: list[str] = []
    try:
        total_pages = len(doc)
        if total_pages == 0:
            return DocumentAnalysis(
                file_path=str(path),
                file_name=path.name,
                file_size_bytes=path.stat().st_size,
                total_pages=0,
                sampled_pages=[],
                doc_type=DocumentType.EMPTY,
                recommended_mode=ExtractionMode.DIRECT,
                detected_languages=[LanguageCode.ENG.value],
                language_confidence=0.0,
                language_rationale="PDF has 0 pages.",
                sample_snippet="",
                warnings=["PDF contains no pages."],
            )

        sample_nums = choose_sample_pages(total_pages, max_samples=max_samples)
        inspections: list[PageInspection] = []
        direct_texts: list[str] = []
        direct_count = 0
        scanned_like_nums: list[int] = []

        for pnum in sample_nums:
            page = doc[pnum - 1]
            insp, raw_text = inspect_page(
                page,
                pnum,
                min_direct_chars=min_direct_chars,
                min_printable_ratio=min_printable_ratio,
            )
            inspections.append(insp)
            if insp.has_direct_text:
                direct_count += 1
                direct_texts.append(raw_text)
            elif insp.image_coverage >= 0.15 or insp.is_garbled:
                scanned_like_nums.append(pnum)

        if direct_count == len(sample_nums):
            doc_type = DocumentType.DIRECT
            recommended_mode = ExtractionMode.DIRECT
        elif direct_count == 0 and scanned_like_nums:
            doc_type = DocumentType.SCANNED
            recommended_mode = ExtractionMode.OCR
        elif direct_count > 0 and scanned_like_nums:
            doc_type = DocumentType.HYBRID
            recommended_mode = ExtractionMode.AUTO
        elif direct_count == 0 and not scanned_like_nums:
            doc_type = DocumentType.EMPTY
            recommended_mode = ExtractionMode.AUTO
        else:
            doc_type = DocumentType.HYBRID
            recommended_mode = ExtractionMode.AUTO

        combined_text = "\n\n".join(direct_texts)
        ocr_probe_used = False

        # Run quick OCR probe only when direct text is unavailable
        if not combined_text.strip() and scanned_like_nums and probe_ocr_if_scanned:
            backend = backend_override if backend_override is not None else get_backend(backend_preference)
            if backend and backend.is_available():
                probe_text, probed_pages, probe_warnings = _probe_ocr_languages(
                    doc, scanned_like_nums, backend
                )
                warnings.extend(probe_warnings)
                if probe_text.strip():
                    combined_text = probe_text
                    ocr_probe_used = True
                    for insp in inspections:
                        if insp.page_number in probed_pages:
                            insp.ocr_probe_used = True
                            insp.snippet = " ".join(probe_text.split())[:240]
            else:
                warnings.append(
                    "This PDF appears to be scanned images, and no OCR engine is installed yet. "
                    "Install Tesseract OCR (or optional EasyOCR) to auto-detect language and extract text."
                )

        if doc_type == DocumentType.HYBRID:
            warnings.append(
                "Mixed direct-text and scanned pages detected. 'auto' mode will use direct extraction "
                "where available and OCR only for image/garbled pages."
            )
        if any(i.is_garbled for i in inspections):
            warnings.append(
                "One or more sampled pages contain garbled/legacy-encoded text. OCR is recommended for those pages."
            )

        lang_result = detect_languages_from_text(combined_text)
        snippet = " ".join(combined_text.split())[:420]

        return DocumentAnalysis(
            file_path=str(path),
            file_name=path.name,
            file_size_bytes=path.stat().st_size,
            total_pages=total_pages,
            sampled_pages=sample_nums,
            doc_type=doc_type,
            recommended_mode=recommended_mode,
            detected_languages=lang_result.languages,
            language_confidence=lang_result.confidence,
            language_rationale=lang_result.rationale,
            sample_snippet=snippet,
            page_samples=inspections,
            ocr_probe_used=ocr_probe_used,
            warnings=list(dict.fromkeys(warnings)),
        )
    finally:
        doc.close()


def suggest_default_output_path(pdf_path: str | Path, start_page: int, end_page: int, total_pages: int) -> Path:
    """Suggest a sensible draft .txt filename reflecting range when partial."""
    p = Path(pdf_path).expanduser()
    base_name = p.name if p.is_dir() else p.stem
    if start_page == 1 and end_page == total_pages:
        return p.with_name(f"{base_name}_draft.txt")
    return p.with_name(f"{base_name}_p{start_page}-{end_page}_draft.txt")
