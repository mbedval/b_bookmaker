"""Optional pure-Python EasyOCR fallback backend (lazy-imported)."""

from __future__ import annotations

import importlib.util
from typing import Iterable

from PIL import Image

from ..languages import resolve_easyocr_langs
from ..models import OCRResult
from .base import OCRBackend


class EasyOCRBackend(OCRBackend):
    name = "easyocr"

    def __init__(self, gpu: bool = False):
        self._gpu = gpu
        self._readers: dict[tuple[str, ...], object] = {}

    def is_available(self) -> bool:
        return importlib.util.find_spec("easyocr") is not None

    def unavailable_reason(self) -> str | None:
        if not self.is_available():
            return (
                "EasyOCR is not installed. Install the optional fallback with: "
                "uv pip install 'b-bookmaker[easyocr]' (or pip install easyocr)."
            )
        return None

    def available_languages(self) -> set[str]:
        if not self.is_available():
            return set()
        # EasyOCR downloads language models on first use
        return {"en", "hi", "la"}

    def _get_reader(self, lang_codes: list[str]):
        import easyocr  # type: ignore

        key = tuple(sorted(lang_codes))
        if key not in self._readers:
            self._readers[key] = easyocr.Reader(list(key), gpu=self._gpu, verbose=False)
        return self._readers[key]

    def recognize(
        self,
        image: Image.Image,
        languages: Iterable[str],
        preprocess: bool = True,
        strip_headers_footers: bool = False,
        highlight_bold: bool = True,
    ) -> OCRResult:
        if not self.is_available():
            raise RuntimeError(self.unavailable_reason() or "EasyOCR backend is unavailable.")

        import numpy as np  # type: ignore

        from ..layout import LineBlock, format_line_blocks, has_devanagari

        easy_langs, warnings = resolve_easyocr_langs(languages)
        reader = self._get_reader(easy_langs)
        img_array = np.array(image.convert("RGB"))
        img_h = max(image.height, 1)
        results = reader.readtext(img_array, detail=1, paragraph=True)

        lines: list[LineBlock] = []
        confs: list[float] = []
        for item in results:
            if len(item) >= 3:
                bbox, text, conf = item[0], str(item[1]), item[2]
                ys = [pt[1] for pt in bbox] if bbox else [0, 0]
                lines.append(
                    LineBlock(
                        text=text,
                        y_top_ratio=min(ys) / img_h,
                        y_bottom_ratio=max(ys) / img_h,
                        is_bold=False,
                        is_paragraph_break_before=True,
                        has_devanagari=has_devanagari(text),
                    )
                )
                try:
                    confs.append(float(conf) * 100.0)
                except (TypeError, ValueError):
                    pass
            elif len(item) == 2:
                bbox, text = item[0], str(item[1])
                ys = [pt[1] for pt in bbox] if bbox else [0, 0]
                lines.append(
                    LineBlock(
                        text=text,
                        y_top_ratio=min(ys) / img_h,
                        y_bottom_ratio=max(ys) / img_h,
                        is_bold=False,
                        is_paragraph_break_before=True,
                        has_devanagari=has_devanagari(text),
                    )
                )

        avg_conf = round(sum(confs) / len(confs), 1) if confs else None
        formatted, stripped_hf, _ = format_line_blocks(
            lines,
            strip_headers_footers=strip_headers_footers,
            highlight_bold=False,  # EasyOCR doesn't expose font weight/word boxes
        )
        return OCRResult(
            text=formatted.strip(),
            confidence=avg_conf,
            engine=self.name,
            language_codes="+".join(easy_langs),
            warnings=warnings,
            stripped_hf_count=stripped_hf,
        )
