"""Layout heuristics for header/footer/page-number stripping and bold mantra formatting."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Sequence

# Devanagari digits ०-९ plus ASCII digits 0-9
_DIGITS = r"[0-9\u0966-\u096F]+"
_ROMAN = r"[ivxlcdmIVXLCDM]{1,7}"

# Standalone page number patterns (Arabic, Devanagari, Roman, with optional wrappers/labels)
_PAGE_NUMBER_PATTERNS = [
    re.compile(rf"^\s*[\[\(\{{\|—–\-·•।॥]*\s*{_DIGITS}\s*[\]\)\}}\|—–\-·•।॥]*\s*$"),
    re.compile(rf"^\s*{_DIGITS}\s*/\s*{_DIGITS}\s*$"),
    re.compile(rf"^\s*(?:page|pg\.?|p\.?|पृष्ठ|पृ\.?|अंक|पत्र)\s*[:.\-]?\s*{_DIGITS}\s*$", re.IGNORECASE),
    re.compile(rf"^\s*[\[\(\|—–\-·•]*\s*{_ROMAN}\s*[\]\)\|—–\-·•]*\s*$"),
]

# Short running header/footer line that starts or ends with a page number
_EDGE_NUMBER_RE = re.compile(
    rf"(^\s*{_DIGITS}\s+[\S\s]{{1,70}}$)|(^[\S\s]{{1,70}}\s+{_DIGITS}\s*$)"
)

_BOLD_FONT_TOKENS = ("bold", "heavy", "black", "demi", "semibold", "extrabold", "bld", "-bd", "_bd")


@dataclass
class LineBlock:
    text: str
    y_top_ratio: float = 0.5
    y_bottom_ratio: float = 0.5
    is_bold: bool = False
    is_paragraph_break_before: bool = False
    has_devanagari: bool = False


def has_devanagari(text: str) -> bool:
    return any(0x0900 <= ord(ch) <= 0x097F for ch in text)


def is_bold_font_span(flags: int, font_name: str) -> bool:
    """Detect whether a PyMuPDF span is bold via flags or font name."""
    if flags & 16:  # Bit 4 (2^4) = bold in PyMuPDF
        return True
    low = (font_name or "").lower()
    return any(tok in low for tok in _BOLD_FONT_TOKENS)


def is_page_number_line(text: str) -> bool:
    """Return True if a line is a standalone page number (Arabic, Devanagari, or Roman)."""
    s = (text or "").strip()
    if not s or len(s) > 28:
        return False
    # Guard against short Sanskrit words that accidentally look like Roman numerals (e.g. "I", "V")
    if s in {"I", "i", "V", "v", "X", "x"} and len(s) == 1:
        # Single-letter Roman numerals are valid only as actual page numbers in header/footer bands
        return True
    return any(pat.match(s) for pat in _PAGE_NUMBER_PATTERNS)


def is_header_or_footer_line(
    text: str,
    y_top_ratio: float,
    y_bottom_ratio: float,
    is_first: bool = False,
    is_last: bool = False,
    total_lines: int = 2,
    header_band: float = 0.115,
    footer_band: float = 0.885,
) -> bool:
    """Decide whether a line belongs to a running header, footer, or page number."""
    s = (text or "").strip()
    if not s:
        return False

    in_header_zone = y_bottom_ratio <= header_band or (is_first and y_top_ratio <= 0.085)
    in_footer_zone = y_top_ratio >= footer_band or (is_last and y_bottom_ratio >= 0.915)

    if not in_header_zone and not in_footer_zone:
        return False

    # Standalone page number anywhere in top/bottom band -> definitely strip
    if is_page_number_line(s):
        return True

    # Short line with leading/trailing page number in top/bottom band -> strip
    if len(s) <= 85 and _EDGE_NUMBER_RE.match(s):
        return True

    # Never strip non-numbered text if it is the only line on the page
    if total_lines < 2:
        return False

    # Tighter margin band for non-numbered running headers (so 1-inch body text isn't dropped)
    if y_bottom_ratio <= 0.085 and len(s) <= 95:
        if not any(s.startswith(prefix) for prefix in ("ॐ", "श्री", "अथ ", "नमः", "नमो ")):
            return True

    # Tighter margin band for non-numbered running footers
    if y_top_ratio >= 0.915 and len(s) <= 80:
        return True

    return False


def compute_otsu_threshold(gray_values) -> int:
    """Compute a simple Otsu binarization threshold for a grayscale numpy array."""
    import numpy as np

    hist, _ = np.histogram(gray_values.ravel(), bins=256, range=(0, 256))
    total = gray_values.size
    if total == 0:
        return 180

    sum_total = float(np.dot(np.arange(256), hist))
    sum_b = 0.0
    w_b = 0.0
    max_var = -1.0
    threshold = 180

    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        between_var = w_b * w_f * (m_b - m_f) ** 2
        if between_var > max_var:
            max_var = between_var
            threshold = t

    return max(40, min(threshold, 225))


def estimate_line_boldness(
    gray_array,
    word_boxes: Sequence[tuple[int, int, int, int]],
    threshold: int,
) -> float | None:
    """Compute mean ink density across word boxes for a single OCR line."""
    import numpy as np

    h, w = gray_array.shape[:2]
    densities: list[float] = []
    weights: list[int] = []

    for x0, y0, x1, y1 in word_boxes:
        cx0 = max(0, min(w - 1, int(x0)))
        cy0 = max(0, min(h - 1, int(y0)))
        cx1 = max(cx0 + 1, min(w, int(x1)))
        cy1 = max(cy0 + 1, min(h, int(y1)))
        if (cx1 - cx0) < 6 or (cy1 - cy0) < 6:
            continue
        patch = gray_array[cy0:cy1, cx0:cx1]
        dark_count = int(np.count_nonzero(patch < threshold))
        area = patch.size
        if area <= 0:
            continue
        densities.append(dark_count / area)
        weights.append(cx1 - cx0)

    if not densities:
        return None
    total_w = sum(weights)
    return sum(d * wt for d, wt in zip(densities, weights)) / max(total_w, 1)


def mark_bold_ocr_lines(
    lines: list[LineBlock],
    line_densities: Sequence[float | None],
    line_x_ranges: Sequence[tuple[int, int]] | None = None,
    ratio_threshold_latin: float = 1.30,
    ratio_threshold_devanagari: float = 1.24,
) -> int:
    """Mark bold/mantra lines using relative ink density plus centering/shloka signals.

    A line is marked bold if:
      1. Its ink density is strongly above the page median (>= 1.24 Devanagari / >= 1.30 Latin), OR
      2. Its ink density is moderately elevated (>= 1.13 Devanagari / >= 1.18 Latin) AND it is
         either indented/centered inside the body margins OR is a verse line ending in । / ।। / ॥.
    This catches slightly lighter scanned mantras (e.g. ratio ~1.18-1.23) without false-triggering
    full-width prose lines that only contain 1-2 inline bold words.
    """
    valid = [d for d, ln in zip(line_densities, lines) if d is not None and len(ln.text.strip()) >= 3]
    if len(valid) < 4:
        return 0

    sorted_vals = sorted(valid)
    median = sorted_vals[len(sorted_vals) // 2]
    if median <= 0.03:
        return 0

    # Estimate page body left/right margins if horizontal line boxes are provided
    body_left: float | None = None
    body_right: float | None = None
    body_width: float = 0.0
    if line_x_ranges and len(line_x_ranges) == len(lines):
        xs_left = sorted(xr[0] for xr, ln in zip(line_x_ranges, lines) if len(ln.text.strip()) >= 12)
        xs_right = sorted(xr[1] for xr, ln in zip(line_x_ranges, lines) if len(ln.text.strip()) >= 12)
        if xs_left and xs_right:
            body_left = float(xs_left[max(0, len(xs_left) // 5)])
            body_right = float(xs_right[min(len(xs_right) - 1, int(len(xs_right) * 0.85))])
            body_width = max(body_right - body_left, 1.0)

    ratios: list[float] = [
        (d / median) if d is not None else 0.0 for d in line_densities
    ]

    bold_count = 0
    for idx, (ln, density, ratio) in enumerate(zip(lines, line_densities, ratios)):
        if density is None:
            continue
        txt = ln.text.strip()
        non_ws = sum(1 for ch in txt if not ch.isspace())
        if non_ws < 3 or is_page_number_line(txt):
            continue

        strong_thresh = ratio_threshold_devanagari if ln.has_devanagari else ratio_threshold_latin
        if ratio >= strong_thresh:
            ln.is_bold = True
            bold_count += 1
            continue

        # Secondary multi-signal check for slightly lighter bold mantras/shlokas
        mod_thresh = 1.13 if ln.has_devanagari else 1.18
        if ratio < mod_thresh:
            continue

        is_centered_or_indented = False
        if body_left is not None and body_right is not None and line_x_ranges is not None and body_width > 50:
            x0, x1 = line_x_ranges[idx]
            left_pad = (x0 - body_left) / body_width
            right_pad = (body_right - x1) / body_width
            if left_pad >= 0.08 and right_pad >= 0.05:
                is_centered_or_indented = True

        ends_like_shloka = ln.has_devanagari and (
            txt.endswith(("।", "।।", "॥", "||"))
            and (is_centered_or_indented or len(txt) <= 75)
        )
        # Check if previous line already looked like a bold/centered line (2-line mantra pair)
        prev_is_bold = idx > 0 and lines[idx - 1].is_bold

        if is_centered_or_indented or (ends_like_shloka and prev_is_bold):
            ln.is_bold = True
            bold_count += 1

    return bold_count


def format_line_blocks(
    lines: Iterable[LineBlock],
    strip_headers_footers: bool = False,
    highlight_bold: bool = True,
) -> tuple[str, int, int]:
    """Filter optional headers/footers and format bold/mantra paragraphs with surrounding blank lines.

    Returns (formatted_text, stripped_hf_count, bold_paragraph_count).
    """
    raw_lines = [ln for ln in lines if ln.text and ln.text.strip()]
    if not raw_lines:
        return "", 0, 0

    kept: list[LineBlock] = []
    stripped_count = 0

    if strip_headers_footers:
        total = len(raw_lines)
        for idx, ln in enumerate(raw_lines):
            if is_header_or_footer_line(
                ln.text,
                y_top_ratio=ln.y_top_ratio,
                y_bottom_ratio=ln.y_bottom_ratio,
                is_first=(idx == 0),
                is_last=(idx == total - 1),
                total_lines=total,
            ):
                stripped_count += 1
                continue
            kept.append(ln)
    else:
        kept = raw_lines

    if not kept:
        return "", stripped_count, 0

    # Group consecutive lines into paragraphs (preserving bold vs normal transitions)
    paragraphs: list[tuple[bool, list[str]]] = []
    cur_bold = kept[0].is_bold if highlight_bold else False
    cur_lines: list[str] = [kept[0].text.strip()]

    for ln in kept[1:]:
        ln_bold = ln.is_bold if highlight_bold else False
        should_split = ln.is_paragraph_break_before or (ln_bold != cur_bold)
        if should_split:
            paragraphs.append((cur_bold, cur_lines))
            cur_bold = ln_bold
            cur_lines = [ln.text.strip()]
        else:
            cur_lines.append(ln.text.strip())

    paragraphs.append((cur_bold, cur_lines))

    bold_para_count = 0
    parts: list[str] = []
    for idx, (is_bold, para_lines) in enumerate(paragraphs):
        para_text = "\n".join(para_lines).strip()
        if not para_text:
            continue
        if highlight_bold and is_bold:
            bold_para_count += 1
            if parts:
                # Extra blank line before bold/mantra paragraph (2 blank lines = \n\n\n)
                parts.append("\n\n\n")
            parts.append(para_text)
            if idx < len(paragraphs) - 1:
                # Extra blank line after bold/mantra paragraph
                parts.append("\n\n\n")
        else:
            if parts and not parts[-1].endswith("\n"):
                parts.append("\n\n")
            parts.append(para_text)

    combined = "".join(parts).strip()
    # Keep at most 2 blank lines (\n\n\n) around bold mantras
    combined = re.sub(r"\n{4,}", "\n\n\n", combined)
    return combined, stripped_count, bold_para_count
