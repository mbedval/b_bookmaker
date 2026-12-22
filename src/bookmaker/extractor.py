"""Core PDF-to-TXT extraction engine with page range, progress, and cancellation."""

from __future__ import annotations

import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import pymupdf as fitz  # PyMuPDF

from .analyzer import inspect_page, render_page_image
from .languages import format_languages_human, normalize_languages
from .layout import (
    LineBlock,
    format_line_blocks,
    has_devanagari,
    is_bold_font_span,
)
from .models import (
    ExtractionMode,
    ExtractionOptions,
    ExtractionSummary,
    PageMethod,
    PageResult,
    ProgressEvent,
)
from .ocr.base import OCRBackend
from .ocr.factory import get_backend

ProgressCallback = Callable[[ProgressEvent], None]


def extract_direct_page_text(
    page: fitz.Page,
    strip_headers_footers: bool = False,
    highlight_bold: bool = True,
) -> tuple[str, int, int]:
    """Extract direct PDF text with optional header/footer stripping and bold mantra spacing."""
    if not strip_headers_footers and not highlight_bold:
        return page.get_text("text") or "", 0, 0

    page_h = max(float(page.rect.height), 1.0)
    page_dict = page.get_text("dict")
    lines: list[LineBlock] = []

    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:  # text blocks only
            continue
        block_lines = block.get("lines", [])
        for li, line in enumerate(block_lines):
            spans = line.get("spans", [])
            if not spans:
                continue
            pieces: list[str] = []
            total_chars = 0
            bold_chars = 0
            for sp in spans:
                txt = sp.get("text", "")
                if not txt:
                    continue
                pieces.append(txt)
                non_ws = sum(1 for ch in txt if not ch.isspace())
                if non_ws > 0:
                    total_chars += non_ws
                    if is_bold_font_span(int(sp.get("flags", 0)), str(sp.get("font", ""))):
                        bold_chars += non_ws
            line_text = "".join(pieces).strip()
            if not line_text:
                continue
            bbox = line.get("bbox", (0, 0, 0, 0))
            deva = has_devanagari(line_text)
            bold_threshold = 0.45 if deva else 0.60
            is_bold = total_chars >= 2 and (bold_chars / total_chars) >= bold_threshold
            lines.append(
                LineBlock(
                    text=line_text,
                    y_top_ratio=float(bbox[1]) / page_h,
                    y_bottom_ratio=float(bbox[3]) / page_h,
                    is_bold=is_bold,
                    is_paragraph_break_before=(li == 0 and len(lines) > 0),
                    has_devanagari=deva,
                )
            )

    if not lines:
        return "", 0, 0

    return format_line_blocks(
        lines,
        strip_headers_footers=strip_headers_footers,
        highlight_bold=highlight_bold,
    )


def clean_extracted_text(text: str, preserve_extra_blank: bool = False) -> str:
    """Gentle cleanup preserving stanza/paragraph structure for manual proofreading."""
    if not text:
        return ""
    # Normalize CRLF/CR to LF
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove trailing whitespace per line
    t = "\n".join(line.rstrip() for line in t.split("\n"))
    # Preserve up to 2 blank lines (\n\n\n) around bold/mantra paragraphs when enabled
    if preserve_extra_blank:
        t = re.sub(r"\n{4,}", "\n\n\n", t)
    else:
        t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def format_page_block(result: PageResult, include_page_markers: bool = True) -> str:
    """Format a single extracted page for the draft .txt file."""
    body = result.text.strip()
    if not include_page_markers:
        return body

    header = f"=== Page {result.page_number} ==="
    if body:
        return f"{header}\n{body}"
    return header


def build_draft_header(
    options: ExtractionOptions,
    start_page: int,
    end_page: int,
    total_pdf_pages: int,
    languages: list[str],
) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "############################################################",
        "# b_bookmaker — Draft Text Extraction (For Manual Review)",
        f"# Source    : {Path(options.pdf_path).name}",
        f"# Pages     : {start_page}-{end_page} of {total_pdf_pages}",
        f"# Languages : {format_languages_human(languages)} ({', '.join(languages)})",
        f"# Mode      : {options.mode.value}",
        f"# Created   : {now}",
        "############################################################",
    ]
    return "\n".join(lines)


def count_words(text: str) -> int:
    return len(re.findall(r"\S+", text)) if text else 0


def extract_pdf_to_text(
    options: ExtractionOptions,
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    backend_override: OCRBackend | None = None,
) -> ExtractionSummary:
    """Extract a PDF (or folder of page images) range into a UTF-8 draft .txt file."""
    pdf_path = Path(options.pdf_path).expanduser().resolve()
    if pdf_path.is_dir():
        from .image_sources import extract_images_to_text

        return extract_images_to_text(
            options,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
            backend_override=backend_override,
        )
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file or image folder not found: {pdf_path}")

    languages = normalize_languages(options.languages)
    out_path = Path(options.output_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(str(pdf_path))
    start_time = time.monotonic()
    warnings: list[str] = []
    backend: OCRBackend | None = backend_override
    backend_checked = backend_override is not None
    backend_used: str | None = backend_override.name if backend_override else None

    try:
        total_pdf_pages = len(doc)
        if total_pdf_pages == 0:
            raise ValueError("PDF file contains no pages.")

        start_page = max(1, int(options.start_page))
        end_page = total_pdf_pages if options.end_page is None else int(options.end_page)
        if start_page > total_pdf_pages:
            raise ValueError(
                f"start_page ({start_page}) exceeds total pages ({total_pdf_pages})."
            )
        if end_page < start_page:
            raise ValueError(
                f"end_page ({end_page}) cannot be less than start_page ({start_page})."
            )
        if end_page > total_pdf_pages:
            warnings.append(
                f"end_page clamped from {end_page} to {total_pdf_pages} (document length)."
            )
            end_page = total_pdf_pages

        total_in_range = end_page - start_page + 1
        strip_hf = options.should_strip_headers_footers()
        highlight_bold = options.highlight_bold

        # Decide whether to write header
        write_mode = "a" if options.append and out_path.exists() and out_path.stat().st_size > 0 else "w"
        with out_path.open(write_mode, encoding="utf-8", newline="\n") as fh:
            if options.include_header:
                if write_mode == "w":
                    header = build_draft_header(options, start_page, end_page, total_pdf_pages, languages)
                    fh.write(header + "\n\n")
                else:
                    fh.write(
                        f"\n\n# --- Appended range: pages {start_page}-{end_page} "
                        f"({format_languages_human(languages)}) ---\n\n"
                    )
                fh.flush()

            completed = 0
            direct_pages = 0
            ocr_pages = 0
            empty_pages = 0
            error_pages = 0
            total_words = 0
            total_chars = 0
            ocr_confs: list[float] = []
            cancelled = False

            if progress_callback:
                progress_callback(
                    ProgressEvent(
                        page_number=start_page,
                        completed_pages=0,
                        total_pages=total_in_range,
                        percent=0.0,
                        method="starting",
                        elapsed_seconds=0.0,
                        avg_seconds_per_page=0.0,
                        eta_seconds=None,
                        total_words=0,
                        total_chars=0,
                        direct_pages=0,
                        ocr_pages=0,
                        empty_pages=0,
                        error_pages=0,
                        avg_ocr_confidence=None,
                        message=f"Starting extraction for pages {start_page}-{end_page}...",
                        output_path=str(out_path),
                    )
                )

            def _ensure_ocr_backend() -> OCRBackend | None:
                nonlocal backend, backend_checked, backend_used
                if not backend_checked:
                    backend = get_backend(options.backend)
                    backend_checked = True
                if backend and backend.is_available():
                    backend_used = backend.name
                    return backend
                return None

            # Fail fast if OCR-only mode is requested and no engine exists
            if options.mode == ExtractionMode.OCR:
                if _ensure_ocr_backend() is None:
                    reason = (
                        backend.unavailable_reason()
                        if backend is not None
                        else "No OCR backend is installed. Install Tesseract OCR (winget install UB-Mannheim.TesseractOCR) or optional EasyOCR."
                    )
                    raise RuntimeError(reason)

            for page_num in range(start_page, end_page + 1):
                if cancel_event and cancel_event.is_set():
                    cancelled = True
                    break

                page_start = time.monotonic()
                page = doc[page_num - 1]
                page_warning: str | None = None
                method = PageMethod.EMPTY
                text = ""
                ocr_conf: float | None = None
                engine_name: str | None = None
                lang_codes_used: str | None = None

                try:
                    use_ocr = False
                    raw_direct_text = ""

                    if options.mode == ExtractionMode.DIRECT:
                        raw_direct_text = page.get_text("text") or ""
                        use_ocr = False
                    elif options.mode == ExtractionMode.OCR:
                        use_ocr = True
                    else:  # AUTO
                        insp, raw_direct_text = inspect_page(
                            page,
                            page_num,
                            min_direct_chars=options.min_direct_chars,
                            min_printable_ratio=options.min_printable_ratio,
                        )
                        if insp.has_direct_text:
                            use_ocr = False
                        elif insp.image_coverage >= 0.08 or insp.is_garbled:
                            use_ocr = True
                        elif insp.char_count > 0:
                            # Tiny text with no image (e.g., chapter divider page)
                            use_ocr = False
                        else:
                            # Completely blank page
                            use_ocr = False

                    if use_ocr:
                        active_backend = _ensure_ocr_backend()
                        if active_backend is None:
                            # Graceful fallback in auto mode: keep direct text if any, warn user
                            if raw_direct_text.strip():
                                method = PageMethod.DIRECT
                                text, _, _ = extract_direct_page_text(
                                    page,
                                    strip_headers_footers=strip_hf,
                                    highlight_bold=highlight_bold,
                                )
                                page_warning = (
                                    f"Page {page_num} needs OCR but no OCR engine is available; "
                                    f"kept raw embedded text."
                                )
                            else:
                                method = PageMethod.ERROR
                                page_warning = (
                                    f"Page {page_num} is a scanned image, but no OCR engine is installed."
                                )
                            warnings.append(page_warning)
                        else:
                            img = render_page_image(page, dpi=options.dpi)
                            ocr_res = active_backend.recognize(
                                img,
                                languages,
                                preprocess=options.preprocess_images,
                                strip_headers_footers=strip_hf,
                                highlight_bold=highlight_bold,
                            )
                            method = PageMethod.OCR
                            text = ocr_res.text
                            ocr_conf = ocr_res.confidence
                            engine_name = ocr_res.engine
                            lang_codes_used = ocr_res.language_codes
                            if ocr_res.warnings:
                                for w in ocr_res.warnings:
                                    if w not in warnings:
                                        warnings.append(w)
                    else:
                        if raw_direct_text.strip():
                            method = PageMethod.DIRECT
                            text, _, _ = extract_direct_page_text(
                                page,
                                strip_headers_footers=strip_hf,
                                highlight_bold=highlight_bold,
                            )
                        else:
                            method = PageMethod.EMPTY
                            text = ""

                except Exception as exc:
                    method = PageMethod.ERROR
                    page_warning = str(exc)
                    warnings.append(f"Page {page_num}: {exc}")

                if options.cleanup_whitespace and text:
                    text = clean_extracted_text(text, preserve_extra_blank=highlight_bold)

                duration = time.monotonic() - page_start
                wc = count_words(text)
                cc = len(text)

                p_res = PageResult(
                    page_number=page_num,
                    method=method,
                    text=text,
                    char_count=cc,
                    word_count=wc,
                    ocr_confidence=ocr_conf,
                    engine=engine_name,
                    language_codes=lang_codes_used,
                    duration_seconds=round(duration, 3),
                    warning=page_warning,
                )

                # Write incrementally so cancellation/crash preserves completed pages
                block = format_page_block(p_res, include_page_markers=options.include_page_markers)
                fh.write(block + "\n\n")
                fh.flush()

                completed += 1
                total_words += wc
                total_chars += cc
                if method == PageMethod.DIRECT:
                    direct_pages += 1
                elif method == PageMethod.OCR:
                    ocr_pages += 1
                    if ocr_conf is not None:
                        ocr_confs.append(ocr_conf)
                elif method == PageMethod.EMPTY:
                    empty_pages += 1
                else:
                    error_pages += 1

                elapsed = time.monotonic() - start_time
                avg_per_page = elapsed / completed
                remaining = total_in_range - completed
                eta = avg_per_page * remaining if remaining > 0 else 0.0
                avg_conf = round(sum(ocr_confs) / len(ocr_confs), 1) if ocr_confs else None
                pct = round((completed / total_in_range) * 100.0, 1)

                status_detail = f"Page {page_num} ({method.value})"
                if method == PageMethod.OCR and ocr_conf is not None:
                    status_detail += f" conf={ocr_conf:.0f}%"

                if progress_callback:
                    progress_callback(
                        ProgressEvent(
                            page_number=page_num,
                            completed_pages=completed,
                            total_pages=total_in_range,
                            percent=pct,
                            method=method.value,
                            elapsed_seconds=round(elapsed, 2),
                            avg_seconds_per_page=round(avg_per_page, 2),
                            eta_seconds=round(eta, 1),
                            total_words=total_words,
                            total_chars=total_chars,
                            direct_pages=direct_pages,
                            ocr_pages=ocr_pages,
                            empty_pages=empty_pages,
                            error_pages=error_pages,
                            avg_ocr_confidence=avg_conf,
                            message=status_detail,
                            done=False,
                            cancelled=False,
                            output_path=str(out_path),
                            warning=page_warning,
                        )
                    )

            total_elapsed = round(time.monotonic() - start_time, 2)
            avg_conf_final = round(sum(ocr_confs) / len(ocr_confs), 1) if ocr_confs else None

            if cancelled:
                fh.write(
                    f"# --- Extraction cancelled after page {start_page + completed - 1} "
                    f"({completed}/{total_in_range} pages saved) ---\n"
                )
                fh.flush()

            if progress_callback:
                progress_callback(
                    ProgressEvent(
                        page_number=start_page + completed - 1 if completed else start_page,
                        completed_pages=completed,
                        total_pages=total_in_range,
                        percent=round((completed / total_in_range) * 100.0, 1),
                        method="cancelled" if cancelled else "done",
                        elapsed_seconds=total_elapsed,
                        avg_seconds_per_page=round(total_elapsed / completed, 2) if completed else 0.0,
                        eta_seconds=0.0 if not cancelled else None,
                        total_words=total_words,
                        total_chars=total_chars,
                        direct_pages=direct_pages,
                        ocr_pages=ocr_pages,
                        empty_pages=empty_pages,
                        error_pages=error_pages,
                        avg_ocr_confidence=avg_conf_final,
                        message="Cancelled — partial draft saved." if cancelled else "Extraction complete!",
                        done=True,
                        cancelled=cancelled,
                        output_path=str(out_path),
                    )
                )

            return ExtractionSummary(
                pdf_path=str(pdf_path),
                output_path=str(out_path),
                start_page=start_page,
                end_page=end_page,
                total_pages_in_range=total_in_range,
                completed_pages=completed,
                direct_pages=direct_pages,
                ocr_pages=ocr_pages,
                empty_pages=empty_pages,
                error_pages=error_pages,
                total_words=total_words,
                total_chars=total_chars,
                avg_ocr_confidence=avg_conf_final,
                elapsed_seconds=total_elapsed,
                cancelled=cancelled,
                languages=languages,
                mode=options.mode.value,
                backend_used=backend_used,
                warnings=list(dict.fromkeys(warnings)),
            )
    finally:
        doc.close()
