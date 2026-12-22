"""Tesseract OCR backend with tessdata discovery and preprocessing."""

from __future__ import annotations

import os
import shutil
import threading
import urllib.request
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageOps, ImageFilter

from ..languages import resolve_tesseract_langs
from ..layout import (
    LineBlock,
    compute_otsu_threshold,
    estimate_line_boldness,
    format_line_blocks,
    has_devanagari,
    mark_bold_ocr_lines,
)
from ..models import OCRResult
from .base import OCRBackend

TESSDATA_BEST_URLS = {
    "eng": "https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/eng.traineddata",
    "hin": "https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/hin.traineddata",
    "san": "https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/san.traineddata",
    "lat": "https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/lat.traineddata",
}

WINDOWS_TESSERACT_CANDIDATES = (
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
    Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe",
    Path.home() / "AppData" / "Local" / "Tesseract-OCR" / "tesseract.exe",
)


def find_tesseract_binary() -> str | None:
    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd and Path(env_cmd).is_file():
        return env_cmd
    found = shutil.which("tesseract")
    if found:
        return found
    for candidate in WINDOWS_TESSERACT_CANDIDATES:
        if candidate.is_file():
            return str(candidate)
    return None


def find_tessdata_dir(tesseract_cmd: str | None = None) -> Path | None:
    candidates: list[Path] = []
    # Local workspace tessdata takes priority so setup-tessdata works immediately
    candidates.append(Path.cwd() / "tessdata")
    env_dir = os.environ.get("TESSDATA_PREFIX")
    if env_dir:
        candidates.append(Path(env_dir))
    if tesseract_cmd:
        candidates.append(Path(tesseract_cmd).parent / "tessdata")
    candidates.append(Path(r"C:\Program Files\Tesseract-OCR\tessdata"))
    candidates.append(Path("/usr/share/tesseract-ocr/5/tessdata"))
    candidates.append(Path("/usr/share/tesseract-ocr/4.00/tessdata"))

    # Prefer directory containing the most traineddata files (and at least one)
    best_dir: Path | None = None
    best_count = 0
    for c in candidates:
        if c.is_dir():
            count = sum(1 for _ in c.glob("*.traineddata"))
            if count > best_count:
                best_count = count
                best_dir = c
    return best_dir


def list_tessdata_languages(tessdata_dir: Path | None) -> set[str]:
    langs: set[str] = set()
    if tessdata_dir and tessdata_dir.is_dir():
        for p in tessdata_dir.glob("*.traineddata"):
            langs.add(p.stem)
    return langs


def download_tessdata_best(
    langs: Iterable[str] = ("eng", "hin", "san", "lat"),
    target_dir: Path | None = None,
    progress_callback=None,
) -> list[Path]:
    """Download tessdata_best traineddata files into target_dir."""
    dest = target_dir or (Path.cwd() / "tessdata")
    dest.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []

    for lang in langs:
        url = TESSDATA_BEST_URLS.get(lang)
        if not url:
            raise ValueError(
                f"No tessdata_best URL configured for '{lang}'. "
                f"Available: {', '.join(TESSDATA_BEST_URLS.keys())}"
            )
        out_path = dest / f"{lang}.traineddata"
        if progress_callback:
            progress_callback(lang, f"Downloading {lang}.traineddata...")
        urllib.request.urlretrieve(url, out_path)
        downloaded.append(out_path)
        if progress_callback:
            progress_callback(lang, f"Saved {out_path}")
    return downloaded


def preprocess_for_ocr(image: Image.Image) -> Image.Image:
    """Gentle preprocessing tailored for scanned book pages (especially Devanagari/IAST)."""
    gray = image.convert("L")
    # Autocontrast boosts faded scans without destroying thin diacritics or shirorekha
    enhanced = ImageOps.autocontrast(gray, cutoff=1)
    # Very gentle sharpening helps diacritics (ā, ṃ, ḥ, matras) stand out
    sharpened = enhanced.filter(ImageFilter.UnsharpMask(radius=1.0, percent=80, threshold=3))
    return sharpened


_TESSDATA_ENV_LOCK = threading.Lock()


class TesseractBackend(OCRBackend):
    name = "tesseract"

    def __init__(self, tesseract_cmd: str | None = None, tessdata_dir: Path | None = None):
        self._cmd = tesseract_cmd or find_tesseract_binary()
        self._tessdata_dir = tessdata_dir or find_tessdata_dir(self._cmd)
        self._pytesseract = None
        if self._cmd:
            try:
                import pytesseract

                pytesseract.pytesseract.tesseract_cmd = self._cmd
                self._pytesseract = pytesseract
            except ImportError:
                self._pytesseract = None

    @property
    def command_path(self) -> str | None:
        return self._cmd

    @property
    def tessdata_dir(self) -> Path | None:
        return self._tessdata_dir

    def is_available(self) -> bool:
        return self._cmd is not None and self._pytesseract is not None

    def unavailable_reason(self) -> str | None:
        if self._cmd is None:
            return (
                "Tesseract OCR executable not found. On Windows, install it with: "
                "winget install UB-Mannheim.TesseractOCR  "
                "(then run 'bookmaker setup-tessdata' to get eng, hin, san, lat models)."
            )
        if self._pytesseract is None:
            return "Python package 'pytesseract' is not installed."
        return None

    def available_languages(self) -> set[str]:
        return list_tessdata_languages(self._tessdata_dir)

    def _build_config(self) -> str:
        # OEM 1 = LSTM only (best with tessdata_best), PSM 3 = auto page segmentation.
        # Do NOT pass --tessdata-dir with quotes here: pytesseract keeps literal quotes
        # on Windows and breaks paths containing spaces (e.g. C:\Program Files\...).
        # Instead we pass TESSDATA_PREFIX via the environment in recognize().
        return "--oem 1 --psm 3"

    def _default_tessdata_dir(self) -> Path | None:
        if not self._cmd:
            return None
        return Path(self._cmd).parent / "tessdata"

    def recognize(
        self,
        image: Image.Image,
        languages: Iterable[str],
        preprocess: bool = True,
        strip_headers_footers: bool = False,
        highlight_bold: bool = True,
    ) -> OCRResult:
        if not self.is_available():
            raise RuntimeError(self.unavailable_reason() or "Tesseract backend is unavailable.")

        avail = self.available_languages()
        lang_str, warnings = resolve_tesseract_langs(languages, avail)

        config = self._build_config()
        prepared = preprocess_for_ocr(image) if preprocess else image.convert("L")

        # Set TESSDATA_PREFIX only when using a non-default tessdata directory
        # (and avoid quoting issues on Windows paths with spaces).
        assert self._pytesseract is not None
        default_dir = self._default_tessdata_dir()
        use_custom_env = (
            self._tessdata_dir is not None
            and self._tessdata_dir.is_dir()
            and (default_dir is None or self._tessdata_dir.resolve() != default_dir.resolve())
        )

        need_layout = strip_headers_footers or highlight_bold

        def _run_tesseract():
            txt = "" if need_layout else self._pytesseract.image_to_string(
                prepared, lang=lang_str, config=config
            )
            data = None
            data_err = None
            try:
                data = self._pytesseract.image_to_data(
                    prepared,
                    lang=lang_str,
                    config=config,
                    output_type=self._pytesseract.Output.DICT,
                )
            except Exception as exc:  # pragma: no cover - defensive
                data_err = exc
            if need_layout and (data is None or data_err is not None):
                txt = self._pytesseract.image_to_string(prepared, lang=lang_str, config=config)
            return txt, data, data_err

        if use_custom_env:
            with _TESSDATA_ENV_LOCK:
                prev_prefix = os.environ.get("TESSDATA_PREFIX")
                os.environ["TESSDATA_PREFIX"] = str(self._tessdata_dir)
                try:
                    text, data, data_err = _run_tesseract()
                finally:
                    if prev_prefix is None:
                        os.environ.pop("TESSDATA_PREFIX", None)
                    else:
                        os.environ["TESSDATA_PREFIX"] = prev_prefix
        else:
            text, data, data_err = _run_tesseract()

        avg_conf: float | None = None
        stripped_hf_count = 0
        bold_para_count = 0

        if data_err is not None:
            warnings.append(f"Could not compute word confidence: {data_err}")
        elif data is not None:
            confs = []
            for raw_conf, word in zip(data.get("conf", []), data.get("text", [])):
                if not str(word).strip():
                    continue
                try:
                    c = float(raw_conf)
                except (TypeError, ValueError):
                    continue
                if c >= 0:
                    confs.append(c)
            if confs:
                avg_conf = round(sum(confs) / len(confs), 1)

            if need_layout:
                formatted, stripped_hf_count, bold_para_count = _build_layout_text_from_tsv(
                    prepared=prepared,
                    data=data,
                    strip_headers_footers=strip_headers_footers,
                    highlight_bold=highlight_bold,
                )
                if formatted or stripped_hf_count > 0:
                    text = formatted
                elif not text.strip():
                    # Fallback if Tesseract returned no usable layout tokens
                    text = ""

        return OCRResult(
            text=text.strip(),
            confidence=avg_conf,
            engine=self.name,
            language_codes=lang_str,
            warnings=warnings,
            stripped_hf_count=stripped_hf_count,
            bold_paragraph_count=bold_para_count,
        )


def _build_layout_text_from_tsv(
    prepared: Image.Image,
    data: dict,
    strip_headers_footers: bool,
    highlight_bold: bool,
) -> tuple[str, int, int]:
    """Reconstruct lines from Tesseract image_to_data with header stripping & bold detection."""
    img_h = max(prepared.height, 1)
    n = len(data.get("text", []))
    grouped: dict[tuple[int, int, int], dict] = {}
    order: list[tuple[int, int, int]] = []

    for i in range(n):
        word = str(data["text"][i]).strip()
        if not word:
            continue
        key = (
            int(data["block_num"][i]),
            int(data["par_num"][i]),
            int(data["line_num"][i]),
        )
        left = int(data["left"][i])
        top = int(data["top"][i])
        width = int(data["width"][i])
        height = int(data["height"][i])
        if key not in grouped:
            grouped[key] = {
                "words": [],
                "boxes": [],
                "top": top,
                "bottom": top + height,
            }
            order.append(key)
        entry = grouped[key]
        entry["words"].append(word)
        entry["boxes"].append((left, top, left + width, top + height))
        entry["top"] = min(entry["top"], top)
        entry["bottom"] = max(entry["bottom"], top + height)

    if not order:
        return "", 0, 0

    lines: list[LineBlock] = []
    word_box_lists: list[list[tuple[int, int, int, int]]] = []
    prev_par: tuple[int, int] | None = None

    for key in order:
        entry = grouped[key]
        line_text = " ".join(entry["words"])
        par_key = (key[0], key[1])
        is_par_break = prev_par is not None and par_key != prev_par
        prev_par = par_key
        lines.append(
            LineBlock(
                text=line_text,
                y_top_ratio=entry["top"] / img_h,
                y_bottom_ratio=entry["bottom"] / img_h,
                is_bold=False,
                is_paragraph_break_before=is_par_break,
                has_devanagari=has_devanagari(line_text),
            )
        )
        word_box_lists.append(entry["boxes"])

    # Detect bold/mantra lines via relative ink density across word boxes
    if highlight_bold and len(lines) >= 4:
        import numpy as np

        gray_arr = np.array(prepared.convert("L"))
        threshold = compute_otsu_threshold(gray_arr)
        densities = [
            estimate_line_boldness(gray_arr, boxes, threshold)
            for boxes in word_box_lists
        ]
        # Exclude likely header/footer lines from biasing the median density
        mark_lines = []
        mark_densities = []
        mark_x_ranges = []
        for ln, dens, boxes in zip(lines, densities, word_box_lists):
            in_edge = ln.y_bottom_ratio <= 0.11 or ln.y_top_ratio >= 0.89
            if strip_headers_footers and in_edge:
                continue
            mark_lines.append(ln)
            mark_densities.append(dens)
            x0 = min(b[0] for b in boxes)
            x1 = max(b[2] for b in boxes)
            mark_x_ranges.append((x0, x1))
        mark_bold_ocr_lines(mark_lines, mark_densities, line_x_ranges=mark_x_ranges)

    return format_line_blocks(
        lines,
        strip_headers_footers=strip_headers_footers,
        highlight_bold=highlight_bold,
    )
