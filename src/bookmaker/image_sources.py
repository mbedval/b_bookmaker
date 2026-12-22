"""Support for reading and OCR-extracting folders of scanned book page images."""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from .languages import detect_languages_from_text, normalize_languages
from .models import (
    DocumentAnalysis,
    DocumentType,
    ExtractionMode,
    ExtractionOptions,
    ExtractionSummary,
    LanguageCode,
    OCRBackendType,
    PageInspection,
    PageMethod,
    PageResult,
    ProgressEvent,
)
from .ocr.base import OCRBackend
from .ocr.factory import get_backend

SUPPORTED_IMAGE_EXTENSIONS = frozenset(
    {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
)

_NATURAL_SPLIT_RE = re.compile(r"(\d+)")


def natural_sort_key(path: Path) -> list[Any]:
    """Sort filenames naturally so page_2.png comes before page_10.png."""
    return [
        int(tok) if tok.isdigit() else tok.lower()
        for tok in _NATURAL_SPLIT_RE.split(path.name)
    ]


def list_image_files(folder_path: str | Path) -> list[Path]:
    """Return naturally sorted supported image files inside folder_path (non-recursive)."""
    folder = Path(folder_path).expanduser().resolve()
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a directory: {folder}")
    files = [
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ]
    files.sort(key=natural_sort_key)
    return files


def load_image_upright(image_path: Path) -> Image.Image:
    """Open an image file, honoring EXIF orientation, and convert to RGB."""
    with Image.open(image_path) as raw:
        oriented = ImageOps.exif_transpose(raw)
        return oriented.convert("RGB")


def _choose_sample_indices(total: int, max_samples: int = 5) -> list[int]:
    if total <= 0:
        return []
    if total <= max_samples:
        return list(range(1, total + 1))
    candidates = [1, 2, 3]
    if max_samples >= 4:
        candidates.append(max(4, total // 2))
    if max_samples >= 5:
        candidates.append(max(4, int(total * 0.75)))
    return sorted({p for p in candidates if 1 <= p <= total})[:max_samples]


def analyze_image_folder(
    folder_path: str | Path,
    max_samples: int = 5,
    probe_ocr: bool = True,
    backend_override: OCRBackend | None = None,
    backend_preference: OCRBackendType | str = OCRBackendType.AUTO,
) -> DocumentAnalysis:
    """Analyze a folder of page images as a scanned book source."""
    folder = Path(folder_path).expanduser().resolve()
    if not folder.is_dir():
        raise FileNotFoundError(f"Image folder not found: {folder}")

    images = list_image_files(folder)
    total_size = sum(p.stat().st_size for p in images)
    if not images:
        supported = ", ".join(sorted(SUPPORTED_IMAGE_EXTENSIONS))
        raise ValueError(
            f"No supported image files found in '{folder}'. Supported formats: {supported}"
        )

    total_pages = len(images)
    sample_nums = _choose_sample_indices(total_pages, max_samples=max_samples)
    inspections: list[PageInspection] = []
    warnings: list[str] = []

    for pnum in sample_nums:
        img_path = images[pnum - 1]
        inspections.append(
            PageInspection(
                page_number=pnum,
                char_count=0,
                printable_ratio=0.0,
                image_coverage=1.0,
                has_direct_text=False,
                is_garbled=False,
                snippet="",
                reason=f"Image file: {img_path.name}",
            )
        )

    combined_text = ""
    ocr_probe_used = False
    if probe_ocr:
        backend = backend_override if backend_override is not None else get_backend(backend_preference)
        if backend and backend.is_available():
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
            for pnum in sample_nums[:2]:
                img_path = images[pnum - 1]
                try:
                    img = load_image_upright(img_path)
                    res = backend.recognize(img, probe_langs, preprocess=True)
                    if res.text.strip():
                        texts.append(res.text)
                        for insp in inspections:
                            if insp.page_number == pnum:
                                insp.ocr_probe_used = True
                                insp.snippet = " ".join(res.text.split())[:240]
                    warnings.extend(res.warnings)
                except Exception as exc:
                    warnings.append(f"Probe OCR failed on {img_path.name}: {exc}")

            if texts:
                combined_text = "\n\n".join(texts)
                ocr_probe_used = True
        else:
            warnings.append(
                "No OCR engine is installed yet. Install Tesseract OCR (or optional EasyOCR) "
                "to auto-detect language and extract text from images."
            )

    lang_result = detect_languages_from_text(combined_text)
    snippet = " ".join(combined_text.split())[:420]

    return DocumentAnalysis(
        file_path=str(folder),
        file_name=folder.name,
        file_size_bytes=total_size,
        total_pages=total_pages,
        sampled_pages=sample_nums,
        doc_type=DocumentType.SCANNED,
        recommended_mode=ExtractionMode.OCR,
        detected_languages=lang_result.languages,
        language_confidence=lang_result.confidence,
        language_rationale=lang_result.rationale,
        sample_snippet=snippet,
        page_samples=inspections,
        ocr_probe_used=ocr_probe_used,
        warnings=list(dict.fromkeys(warnings)),
    )


def extract_images_to_text(
    options: ExtractionOptions,
    progress_callback=None,
    cancel_event: threading.Event | None = None,
    backend_override: OCRBackend | None = None,
) -> ExtractionSummary:
    """OCR-extract a range of naturally sorted page images in a folder to a UTF-8 draft .txt file."""
    # Import locally to avoid circular imports with extractor.py
    from .extractor import (
        build_draft_header,
        clean_extracted_text,
        count_words,
        format_page_block,
    )

    folder = Path(options.pdf_path).expanduser().resolve()
    images = list_image_files(folder)
    if not images:
        raise ValueError(f"No supported image files found in: {folder}")

    languages = normalize_languages(options.languages)
    out_path = Path(options.output_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    start_time = time.monotonic()
    warnings: list[str] = []
    total_images = len(images)

    start_page = max(1, int(options.start_page))
    end_page = total_images if options.end_page is None else int(options.end_page)
    if start_page > total_images:
        raise ValueError(f"start_page ({start_page}) exceeds image count ({total_images}).")
    if end_page < start_page:
        raise ValueError(f"end_page ({end_page}) cannot be less than start_page ({start_page}).")
    if end_page > total_images:
        warnings.append(f"end_page clamped from {end_page} to {total_images} (image count).")
        end_page = total_images

    backend: OCRBackend | None = (
        backend_override if backend_override is not None else get_backend(options.backend)
    )
    if backend is None or not backend.is_available():
        reason = (
            backend.unavailable_reason()
            if backend is not None
            else "No OCR backend is installed. Install Tesseract OCR or optional EasyOCR."
        )
        raise RuntimeError(reason)

    total_in_range = end_page - start_page + 1
    strip_hf = options.should_strip_headers_footers()
    highlight_bold = options.highlight_bold
    write_mode = "a" if options.append and out_path.exists() and out_path.stat().st_size > 0 else "w"

    with out_path.open(write_mode, encoding="utf-8", newline="\n") as fh:
        if options.include_header:
            if write_mode == "w":
                header = build_draft_header(options, start_page, end_page, total_images, languages)
                fh.write(header + "\n\n")
            else:
                fh.write(
                    f"\n\n# --- Appended range: images {start_page}-{end_page} ---\n\n"
                )
            fh.flush()

        completed = 0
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
                    message=f"Starting OCR for {total_in_range} image(s)...",
                    output_path=str(out_path),
                )
            )

        for page_num in range(start_page, end_page + 1):
            if cancel_event and cancel_event.is_set():
                cancelled = True
                break

            img_path = images[page_num - 1]
            page_start = time.monotonic()
            text = ""
            ocr_conf: float | None = None
            lang_codes_used: str | None = None
            page_warning: str | None = None
            method = PageMethod.OCR

            try:
                img = load_image_upright(img_path)
                ocr_res = backend.recognize(
                    img,
                    languages,
                    preprocess=options.preprocess_images,
                    strip_headers_footers=strip_hf,
                    highlight_bold=highlight_bold,
                )
                text = ocr_res.text
                ocr_conf = ocr_res.confidence
                lang_codes_used = ocr_res.language_codes
                if ocr_res.warnings:
                    for w in ocr_res.warnings:
                        if w not in warnings:
                            warnings.append(w)
                if not text.strip():
                    method = PageMethod.EMPTY
            except Exception as exc:
                method = PageMethod.ERROR
                page_warning = f"{img_path.name}: {exc}"
                warnings.append(page_warning)

            if options.cleanup_whitespace and text:
                text = clean_extracted_text(text, preserve_extra_blank=highlight_bold)

            wc = count_words(text)
            cc = len(text)
            duration = time.monotonic() - page_start

            p_res = PageResult(
                page_number=page_num,
                method=method,
                text=text,
                char_count=cc,
                word_count=wc,
                ocr_confidence=ocr_conf,
                engine=backend.name,
                language_codes=lang_codes_used,
                duration_seconds=round(duration, 3),
                warning=page_warning,
            )
            block = format_page_block(p_res, include_page_markers=options.include_page_markers)
            fh.write(block + "\n\n")
            fh.flush()

            completed += 1
            total_words += wc
            total_chars += cc
            if method == PageMethod.OCR:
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

            status_detail = f"Page {page_num} ({img_path.name})"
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
                        direct_pages=0,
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
                f"# --- Extraction cancelled after image {start_page + completed - 1} "
                f"({completed}/{total_in_range} images saved) ---\n"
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
                    direct_pages=0,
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
            pdf_path=str(folder),
            output_path=str(out_path),
            start_page=start_page,
            end_page=end_page,
            total_pages_in_range=total_in_range,
            completed_pages=completed,
            direct_pages=0,
            ocr_pages=ocr_pages,
            empty_pages=empty_pages,
            error_pages=error_pages,
            total_words=total_words,
            total_chars=total_chars,
            avg_ocr_confidence=avg_conf_final,
            elapsed_seconds=total_elapsed,
            cancelled=cancelled,
            languages=languages,
            mode=ExtractionMode.OCR.value,
            backend_used=backend.name,
            warnings=list(dict.fromkeys(warnings)),
        )
