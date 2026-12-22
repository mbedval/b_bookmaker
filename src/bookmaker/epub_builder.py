"""Smart mobile-friendly EPUB 3 generator with pagination and page-mapping trace logs."""

from __future__ import annotations

import html
import re
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .image_sources import natural_sort_key
from .languages import detect_languages_from_text


def list_text_files(folder_path: str | Path) -> list[Path]:
    """Return naturally sorted .txt files in folder_path, skipping *_page_map.txt logs."""
    folder = Path(folder_path).expanduser().resolve()
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a directory: {folder}")
    files = [
        p
        for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() == ".txt"
        and not p.name.lower().endswith("_page_map.txt")
    ]
    files.sort(key=natural_sort_key)
    return files

# Matches clean `=== Page 12 ===` as well as legacy `=== Page 12 [OCR: ...] ===`
_PAGE_MARKER_RE = re.compile(
    r"^\s*===\s*Page\s+(\d+)(?:\s*\[[^\]]*\])?\s*===\s*$",
    re.MULTILINE,
)

# Sentence boundary splitter keeping punctuation attached (supports Latin + Devanagari danda/double-danda)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।॥])\s+")

_DC_LANG_MAP = {
    "eng": "en",
    "hin": "hi",
    "san": "sa",
    "san_iast": "sa-Latn",
    "en": "en",
    "hi": "hi",
    "sa": "sa",
}

MOBILE_CSS = """\
@charset "UTF-8";

body {
  font-family: "Noto Serif Devanagari", "Noto Sans Devanagari", "Mangal", Georgia, serif;
  line-height: 1.55;
  margin: 0;
  padding: 0.45em 0.65em 0.8em;
  text-align: left;
  word-wrap: break-word;
  overflow-wrap: break-word;
}

.title-page {
  display: flex;
  flex-direction: column;
  justify-content: center;
  align-items: center;
  min-height: 75vh;
  text-align: center;
  padding: 1.5em 1em;
}

.title-page h1 {
  font-size: 1.7em;
  line-height: 1.3;
  margin: 0 0 0.5em;
}

.title-page .author {
  font-size: 1.02em;
  opacity: 0.8;
  margin: 0.4em 0 1.2em;
}

.title-page .meta {
  font-size: 0.82em;
  opacity: 0.65;
  border-top: 1px solid #999;
  padding-top: 0.7em;
}

.page-body {
  margin: 0;
  padding: 0;
}

p {
  margin: 0 0 0.65em;
  text-align: justify;
  text-indent: 0;
}

.section-heading {
  margin: 1.0em 0 0.45em;
  text-align: center;
  font-size: 1.15em;
  font-weight: 700;
  color: #6b2d16;
  line-height: 1.4;
  page-break-after: avoid;
  break-after: avoid;
}

p.short-statement {
  margin: 0.75em 0;
  text-align: center;
  text-indent: 0;
  font-weight: 600;
  line-height: 1.55;
}

table.mantra-card {
  width: 100%;
  border-collapse: collapse;
  margin: 1.0em 0;
  page-break-inside: avoid;
  break-inside: avoid;
}

table.mantra-card td.mantra-spacer {
  border: none;
  background: none;
  padding: 0;
}

table.mantra-card td.mantra-cell {
  background-color: #faf3e6;
  border: 1px solid #dfc5a6;
  border-top: 3px solid #8f3d1f;
  padding: 0.72em 1.2em;
  text-align: center;
  vertical-align: middle;
}

table.mantra-card p.mantra-line {
  margin: 0.15em 0;
  padding: 0;
  text-align: center;
  text-indent: 0;
  font-weight: 600;
  line-height: 1.65;
}

.page-footer {
  margin-top: 1.0em;
  padding-top: 0.35em;
  border-top: 1px solid #ccc;
  text-align: center;
  font-size: 0.8em;
  opacity: 0.7;
  letter-spacing: 0.04em;
}

.toc-list {
  list-style: none;
  padding-left: 0;
}

.toc-list li {
  margin: 0.35em 0;
  font-size: 0.94em;
}

a {
  color: #8f3d1f;
  text-decoration: none;
}
"""


@dataclass
class SourceBlock:
    text: str
    is_mantra: bool = False
    is_heading: bool = False
    is_short_statement: bool = False


@dataclass
class SourcePage:
    page_number: int
    text: str


@dataclass
class EpubPage:
    epub_page_number: int
    blocks: list[SourceBlock] = field(default_factory=list)
    source_pages: list[int] = field(default_factory=list)

    @property
    def char_count(self) -> int:
        return sum(len(b.text) for b in self.blocks)


@dataclass
class PageMappingEntry:
    source_page: int
    epub_start: int
    epub_end: int
    source_chars: int
    source_lines: int
    shared_with_other_source: bool = False

    @property
    def epub_label(self) -> str:
        if self.epub_start == self.epub_end:
            return f"epub.p{self.epub_start}"
        return f"epub.p{self.epub_start}-{self.epub_end}"

    @property
    def status(self) -> str:
        span = self.epub_end - self.epub_start + 1
        if span > 1:
            return f"split into {span} pages"
        if self.shared_with_other_source:
            return "combined"
        return "fits"

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_page": self.source_page,
            "epub_start": self.epub_start,
            "epub_end": self.epub_end,
            "epub_label": self.epub_label,
            "source_chars": self.source_chars,
            "source_lines": self.source_lines,
            "status": self.status,
        }


@dataclass
class EpubBuildOptions:
    txt_path: str
    output_path: str | None = None
    map_log_path: str | None = None
    title: str | None = None
    author: str = "Unknown"
    language: str | None = None
    max_chars_per_page: int = 2200
    max_lines_per_page: int = 42
    chars_per_mobile_line: int = 54
    flow_pages: bool = True
    include_page_number_footer: bool = True
    highlight_mantras: bool = True


@dataclass
class EpubBuildResult:
    epub_path: str
    map_log_path: str
    title: str
    author: str
    language: str
    source_page_count: int
    epub_page_count: int
    split_source_pages: int
    mappings: list[PageMappingEntry]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "epub_path": self.epub_path,
            "map_log_path": self.map_log_path,
            "title": self.title,
            "author": self.author,
            "language": self.language,
            "source_page_count": self.source_page_count,
            "epub_page_count": self.epub_page_count,
            "split_source_pages": self.split_source_pages,
            "mappings": [m.to_dict() for m in self.mappings],
            "warnings": self.warnings,
        }


def strip_bookmaker_comments(raw_text: str) -> str:
    """Remove leading/trailing # b_bookmaker metadata comment banners if present."""
    t = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = t.split("\n")
    cleaned: list[str] = []
    in_banner = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("####") and len(stripped) >= 10:
            in_banner = not in_banner
            continue
        if in_banner and stripped.startswith("#"):
            continue
        if stripped.startswith("# --- Appended range:") or stripped.startswith("# --- Extraction cancelled"):
            continue
        cleaned.append(line)
    return "\n".join(cleaned)


def parse_source_text_pages(raw_text: str) -> list[SourcePage]:
    """Parse source .txt into ordered SourcePage records."""
    cleaned = strip_bookmaker_comments(raw_text).strip()
    if not cleaned:
        return []

    matches = list(_PAGE_MARKER_RE.finditer(cleaned))
    if not matches:
        return [SourcePage(page_number=1, text=cleaned)]

    pages: list[SourcePage] = []
    # Keep any preamble text before the first marker as page 0 if substantial
    preamble = cleaned[: matches[0].start()].strip()
    if preamble:
        pages.append(SourcePage(page_number=0, text=preamble))

    for idx, match in enumerate(matches):
        page_num = int(match.group(1))
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
        body = cleaned[start:end].strip()
        if body:
            pages.append(SourcePage(page_number=page_num, text=body))
    return pages


def unwrap_prose_lines(text: str) -> str:
    """Join hard OCR line breaks inside prose paragraphs so text fills mobile width cleanly.

    Preserves explicit breaks after verse dandas (॥) and short standalone lines like headings.
    """
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) <= 1:
        return text.strip()

    # Keep line breaks intact if lines end with danda/double-danda (poetry/shlokas including OCR '।।')
    verse_endings = sum(1 for ln in lines if ln.endswith(("॥", "।।", "||")))
    if verse_endings >= max(1, len(lines) // 2):
        return "\n".join(lines)

    out_parts: list[str] = [lines[0]]
    for prev, curr in zip(lines, lines[1:]):
        if prev.endswith("-") and len(prev) > 2 and curr[0].isalpha():
            # Rejoin hyphenated word split across lines
            out_parts[-1] = prev[:-1] + curr
        elif prev.endswith(("॥", "।।", "||")):
            out_parts.append("\n" + curr)
        else:
            out_parts.append(" " + curr)
    return "".join(out_parts).strip()


def is_short_centered_statement(text: str) -> bool:
    """Return True for short standalone statements (invocations, subtitles, brief lines) to center."""
    s = text.strip()
    if not s or "\n" in s:
        return False
    words = s.split()
    if len(s) > 48 or len(words) > 6:
        return False
    # Never center lines introducing the next block (e.g. "जैसा कहा गया है--")
    if s.endswith(("--", "—", ":", ":-")):
        return False
    # Never center continuations from a previous page/sentence
    continuation_starts = ("है।", "हैं।", "था।", "थी।", "थे।", "का ", "की ", "के ", "में ", "से ", "और ", "पर ")
    if s.startswith(continuation_starts):
        return False
    if s[0].islower() and s[0].isascii():
        return False
    # Never center short trailing Hindi prose verbs unless it's a mantra cue
    prose_endings = (
        "जाता है।", "जाती है।", "जाते हैं।", "कहते हैं।", "होता है।", "होती है।",
        "गया है।", "गई है।", "गयी है।", "कहा जाता है।",
    )
    if any(s.endswith(e) for e in prose_endings):
        return False
    return True


def parse_blocks_with_mantras(page_text: str, highlight_mantras: bool = True) -> list[SourceBlock]:
    """Split a source page into paragraphs, flagging concise isolated mantra blocks (\n\n\n)."""
    normalized = page_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    if not highlight_mantras:
        return [
            SourceBlock(text=unwrap_prose_lines(p.strip()), is_mantra=False)
            for p in re.split(r"\n{2,}", normalized)
            if p.strip()
        ]

    # Split while retaining separator newline counts so we detect `\n\n\n` isolation
    tokens = re.split(r"(\n{2,})", normalized)
    raw_paras: list[str] = []
    seps: list[int] = []  # length of newline run before each para (0 for first)

    pending_sep = 0
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("\n"):
            pending_sep = len(tok)
        else:
            txt = tok.strip()
            if txt:
                raw_paras.append(txt)
                seps.append(pending_sep)
                pending_sep = 0

    blocks: list[SourceBlock] = []
    n = len(raw_paras)
    for i, txt in enumerate(raw_paras):
        before_extra = seps[i] >= 3
        after_extra = (i + 1 < n) and seps[i + 1] >= 3
        # True isolated mantra paragraph has extra blank lines on BOTH sides.
        # At a page boundary (i == 0 or i == n - 1), require an explicit mantra cue
        # so the normal paragraph adjacent to a mantra isn't falsely flagged.
        starts_with_mantra_cue = any(
            txt.startswith(cue) for cue in ("ॐ", "ओम्", "नमः", "नमो ", "ऐं ", "ह्रीं ", "श्रीं ", "क्लीं ")
        )
        has_verse_danda = any(mark in txt for mark in ("॥", "।।", "||"))
        is_mantra = (
            (before_extra and after_extra)
            or (i == 0 and after_extra and (starts_with_mantra_cue or has_verse_danda))
            or (i == n - 1 and before_extra and (starts_with_mantra_cue or has_verse_danda))
        )
        # Keep mantra styling for concise mantras/shlokas (not normal prose sandwiched between two mantras!)
        line_count = len([ln for ln in txt.split("\n") if ln.strip()])
        looks_like_hindi_prose = any(
            txt.endswith(end)
            for end in (
                "जाता है।", "जाती है।", "जाते हैं।", "कहते हैं।", "होता है।", "होती है।",
                "होते हैं।", "गया है।", "गई है।", "गयी है।", "कहा जाता है।", "वर्णन है।",
            )
        )
        is_valid_mantra = (
            is_mantra
            and len(txt) <= 240
            and line_count <= 4
            and (has_verse_danda or starts_with_mantra_cue or not looks_like_hindi_prose)
        )
        if is_valid_mantra:
            raw_vlines = [ln.strip() for ln in txt.split("\n") if ln.strip()]
            # If the first line is a short plain heading (no danda/mantra cue) followed by shloka lines,
            # split it cleanly as a centered section heading above the mantra card!
            if (
                len(raw_vlines) >= 2
                and has_verse_danda
                and not any(m in raw_vlines[0] for m in ("।", "।।", "॥", "||"))
                and not any(raw_vlines[0].startswith(c) for c in ("ॐ", "ओम्", "नमः", "नमो "))
                and len(raw_vlines[0]) <= 55
            ):
                blocks.append(SourceBlock(text=raw_vlines[0], is_heading=True))
                blocks.append(SourceBlock(text="\n".join(raw_vlines[1:]), is_mantra=True))
            elif not has_verse_danda and not starts_with_mantra_cue and len(raw_vlines) == 1 and len(raw_vlines[0]) <= 55:
                blocks.append(SourceBlock(text=raw_vlines[0], is_heading=True))
            else:
                blocks.append(SourceBlock(text=txt, is_mantra=True))
        else:
            unwrapped = unwrap_prose_lines(txt)
            is_short = is_short_centered_statement(unwrapped)
            blocks.append(SourceBlock(text=unwrapped, is_short_statement=is_short))
    return blocks


def estimate_visual_lines(text: str, chars_per_line: int = 42) -> int:
    """Estimate how many wrapped lines a block occupies on a typical phone screen."""
    cpl = max(20, chars_per_line)
    total = 0
    for raw_line in text.split("\n"):
        ln = raw_line.strip()
        if not ln:
            total += 1
        else:
            total += max(1, (len(ln) + cpl - 1) // cpl)
    return total


def _split_long_sentence_by_words(text: str, max_chars: int, max_lines: int, chars_per_line: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    cur: list[str] = []
    for word in words:
        candidate = " ".join(cur + [word])
        if cur and (len(candidate) > max_chars or estimate_visual_lines(candidate, chars_per_line) > max_lines):
            chunks.append(" ".join(cur))
            cur = [word]
        else:
            cur.append(word)
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def split_block_for_mobile(
    block: SourceBlock,
    max_chars: int,
    max_lines: int,
    chars_per_line: int = 42,
) -> list[SourceBlock]:
    """Split a single block only if it exceeds the mobile page budget."""
    text = block.text.strip()
    if not text:
        return []
    if len(text) <= max_chars and estimate_visual_lines(text, chars_per_line) <= max_lines:
        return [block]

    # Step 1: try line boundaries first (preserves shloka / verse lines!)
    raw_lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    units: list[str] = []
    for ln in raw_lines:
        if len(ln) <= max_chars and estimate_visual_lines(ln, chars_per_line) <= max_lines:
            units.append(ln)
        else:
            # Step 2: split by sentence punctuation (Latin + Devanagari danda/double danda)
            sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(ln) if s.strip()]
            for sent in sentences:
                if len(sent) <= max_chars and estimate_visual_lines(sent, chars_per_line) <= max_lines:
                    units.append(sent)
                else:
                    # Step 3: fallback to word wrapping
                    units.extend(_split_long_sentence_by_words(sent, max_chars, max_lines, chars_per_line))

    packed: list[SourceBlock] = []
    cur_parts: list[str] = []
    for unit in units:
        sep = "\n" if "\n" in text else " "
        candidate = sep.join(cur_parts + [unit])
        if cur_parts and (
            len(candidate) > max_chars or estimate_visual_lines(candidate, chars_per_line) > max_lines
        ):
            packed.append(SourceBlock(text=sep.join(cur_parts), is_mantra=block.is_mantra))
            cur_parts = [unit]
        else:
            cur_parts.append(unit)
    if cur_parts:
        sep = "\n" if "\n" in text else " "
        packed.append(SourceBlock(text=sep.join(cur_parts), is_mantra=block.is_mantra))
    return packed


def paginate_source_pages(
    source_pages: list[SourcePage],
    max_chars_per_page: int = 2200,
    max_lines_per_page: int = 42,
    chars_per_mobile_line: int = 54,
    flow_pages: bool = True,
    highlight_mantras: bool = True,
) -> tuple[list[EpubPage], list[PageMappingEntry]]:
    """Paginate source pages into mobile-optimized EPUB pages and build exact trace mapping."""
    epub_pages: list[EpubPage] = []
    mappings: list[PageMappingEntry] = []

    current: EpubPage | None = None
    current_chars = 0
    current_lines = 0

    def _start_new_page() -> EpubPage:
        nonlocal current, current_chars, current_lines
        ep = EpubPage(epub_page_number=len(epub_pages) + 1)
        epub_pages.append(ep)
        current = ep
        current_chars = 0
        current_lines = 0
        return ep

    for src in source_pages:
        raw_blocks = parse_blocks_with_mantras(src.text, highlight_mantras=highlight_mantras)
        if not raw_blocks:
            continue

        # Expand only blocks that individually exceed one mobile page
        blocks: list[SourceBlock] = []
        for blk in raw_blocks:
            blocks.extend(
                split_block_for_mobile(
                    blk,
                    max_chars=max_chars_per_page,
                    max_lines=max_lines_per_page,
                    chars_per_line=chars_per_mobile_line,
                )
            )

        src_chars = len(src.text)
        src_lines = estimate_visual_lines(src.text, chars_per_mobile_line)

        if not flow_pages or current is None:
            _start_new_page()

        touched_epub_nums: list[int] = []

        for bi, blk in enumerate(blocks):
            blk_chars = len(blk.text)
            # +1 line gap between paragraphs (extra breathing room for mantras)
            blk_gap = (2 if blk.is_mantra else 1) if current.blocks else 0
            blk_lines = estimate_visual_lines(blk.text, chars_per_mobile_line) + blk_gap

            # Keep-with-next: never strand a section heading or centered invocation at the bottom of a page
            needed_chars = blk_chars
            needed_lines = blk_lines
            if (blk.is_heading or blk.is_short_statement) and (bi + 1 < len(blocks)):
                nxt = blocks[bi + 1]
                needed_chars += len(nxt.text)
                needed_lines += estimate_visual_lines(nxt.text, chars_per_mobile_line) + 2

            would_overflow = bool(current.blocks) and (
                (current_chars + needed_chars > max_chars_per_page)
                or (current_lines + needed_lines > max_lines_per_page)
            )
            if would_overflow:
                _start_new_page()
                blk_lines = estimate_visual_lines(blk.text, chars_per_mobile_line)

            assert current is not None
            current.blocks.append(blk)
            current_chars += blk_chars
            current_lines += blk_lines
            if src.page_number not in current.source_pages:
                current.source_pages.append(src.page_number)
            if current.epub_page_number not in touched_epub_nums:
                touched_epub_nums.append(current.epub_page_number)

        mappings.append(
            PageMappingEntry(
                source_page=src.page_number,
                epub_start=min(touched_epub_nums),
                epub_end=max(touched_epub_nums),
                source_chars=src_chars,
                source_lines=src_lines,
                shared_with_other_source=False,
            )
        )

    # Mark entries that share an EPUB page with another source page (when flow_pages=True)
    epub_usage: dict[int, int] = {}
    for ep in epub_pages:
        if len(ep.source_pages) > 1:
            epub_usage[ep.epub_page_number] = len(ep.source_pages)
    for m in mappings:
        if m.epub_start == m.epub_end and epub_usage.get(m.epub_start, 0) > 1:
            m.shared_with_other_source = True

    return epub_pages, mappings


def build_page_map_log(
    txt_paths: list[Path],
    epub_path: Path,
    mappings: list[PageMappingEntry],
    total_epub_pages: int,
    max_chars: int,
    max_lines: int,
) -> str:
    """Format a human-readable Source -> EPUB page mapping trace log."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    split_count = sum(1 for m in mappings if m.epub_end > m.epub_start)
    src_label = (
        txt_paths[0].name
        if len(txt_paths) == 1
        else f"{len(txt_paths)} files ({', '.join(p.name for p in txt_paths)})"
    )
    lines = [
        "# b_bookmaker — Source-to-EPUB Page Mapping Log",
        f"# Source TXT   : {src_label}",
        f"# Output EPUB  : {epub_path.name}",
        f"# Created      : {now}",
        f"# Source Pages : {len(mappings)}",
        f"# EPUB Pages   : {total_epub_pages}",
        f"# Split Pages  : {split_count}",
        f"# Mobile Budget: max {max_chars} chars / {max_lines} lines per page",
        "",
        f"{'Source Page':<13} ->  {'EPUB Pages':<16} {'Chars':>7}  Status",
        "-" * 62,
    ]
    for m in mappings:
        lines.append(
            f"Page {m.source_page:<8} ->  {m.epub_label:<16} {m.source_chars:>7}  {m.status}"
        )
    lines.append("")
    return "\n".join(lines)


def _estimate_line_visual_em(line: str) -> float:
    """Estimate rendered width of a line in em units (ignoring zero-width combining matras)."""
    import unicodedata

    width = 0.0
    for ch in line:
        cp = ord(ch)
        if ch in ("\u200c", "\u200d") or unicodedata.combining(ch):
            continue
        if (
            0x0900 <= cp <= 0x0903
            or 0x093A <= cp <= 0x094F
            or 0x0951 <= cp <= 0x0957
            or 0x0962 <= cp <= 0x0963
        ):
            continue
        if ch.isspace():
            width += 0.28
        elif ch in "।॥.,;:'\"!?()-–—":
            width += 0.35
        elif 0x0904 <= cp <= 0x0939 or 0x0958 <= cp <= 0x0961:
            width += 0.60
        elif ch.isupper():
            width += 0.62
        else:
            width += 0.50
    return width


def _render_block_html(block: SourceBlock) -> str:
    if block.is_heading:
        escaped = html.escape(block.text)
        inner = "<br />\n".join(escaped.split("\n"))
        return (
            '<h2 class="section-heading" align="center" '
            'style="text-align:center; font-weight:700; margin:1.0em 0 0.45em; '
            'color:#6b2d16; page-break-after:avoid; break-after:avoid;">'
            f"{inner}</h2>"
        )
    if block.is_mantra:
        # Dynamic visual-em width + symmetric multi-column spacers:
        # - Scales snugly around each mantra's actual rendered width (short mantra = compact box,
        #   longer shloka = wider box) on BOTH narrow phones and wide desktops.
        # - Symmetric empty spacers keep the box mathematically dead-center (err = 0.0) in
        #   MuPDF/SumatraPDF (which ignore margin:auto/fit-content and split excess table width
        #   across columns) while modern readers honor width:{card_em}em directly.
        raw_lines = [ln.strip() for ln in block.text.split("\n") if ln.strip()]
        visual_em = max((_estimate_line_visual_em(ln) for ln in raw_lines), default=6.0)
        card_em = round(max(7.0, min(visual_em + 2.0, 34.0)), 1)

        # Keep fewer spacers for very wide mantras so phones don't squeeze them
        side_count = 3 if visual_em >= 20 else 5
        spacer_td = (
            '<td class="mantra-spacer" '
            'style="border:none; background:none; padding:0; font-size:1px;">&#160;</td>'
        )
        spacers_html = "\n    ".join([spacer_td] * side_count)

        line_ps = "\n        ".join(
            '<p class="mantra-line" align="center" style="margin:0.15em 0; padding:0; '
            'text-align:center; text-indent:0; font-weight:600; line-height:1.65;">'
            f"{html.escape(ln)}</p>"
            for ln in raw_lines
        )
        return (
            '<table class="mantra-card" width="100%" '
            'style="width:100%; border-collapse:collapse; margin:1.0em 0; '
            'page-break-inside:avoid; break-inside:avoid;">\n'
            "  <tr>\n"
            f"    {spacers_html}\n"
            f'    <td class="mantra-cell" align="center" '
            f'style="width:{card_em}em; max-width:92%; background-color:#faf3e6; '
            'border:1px solid #dfc5a6; border-top:3px solid #8f3d1f; '
            'padding:0.65em 0.95em; text-align:center; vertical-align:middle;">\n'
            f"        {line_ps}\n"
            "    </td>\n"
            f"    {spacers_html}\n"
            "  </tr>\n"
            "</table>"
        )
    if block.is_short_statement:
        escaped = html.escape(block.text)
        return (
            '<p class="short-statement" align="center" '
            'style="margin:0.75em 0; text-align:center; text-indent:0; '
            'font-weight:600; line-height:1.55;">'
            f"{escaped}</p>"
        )
    escaped = html.escape(block.text)
    inner = "<br />\n".join(escaped.split("\n"))
    return f"<p>{inner}</p>"


def _render_epub_page_xhtml(
    ep: EpubPage,
    book_title: str,
    dc_lang: str,
    include_page_number_footer: bool,
) -> str:
    body_html = "\n".join(_render_block_html(b) for b in ep.blocks)
    footer_html = (
        f'<div class="page-footer">{ep.epub_page_number}</div>'
        if include_page_number_footer
        else ""
    )
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<!DOCTYPE html>\n'
        f'<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="{html.escape(dc_lang)}" lang="{html.escape(dc_lang)}">\n'
        "<head>\n"
        '  <meta charset="utf-8" />\n'
        f"  <title>{html.escape(book_title)} — Page {ep.epub_page_number}</title>\n"
        '  <link rel="stylesheet" type="text/css" href="styles.css" />\n'
        "</head>\n"
        "<body>\n"
        f'  <div class="page-body">\n{body_html}\n  </div>\n'
        f"  {footer_html}\n"
        "</body>\n"
        "</html>\n"
    )


def _render_title_xhtml(
    title: str,
    author: str,
    dc_lang: str,
    source_pages: int,
    epub_pages: int,
) -> str:
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<!DOCTYPE html>\n'
        f'<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="{html.escape(dc_lang)}" lang="{html.escape(dc_lang)}">\n'
        "<head>\n"
        '  <meta charset="utf-8" />\n'
        f"  <title>{html.escape(title)}</title>\n"
        '  <link rel="stylesheet" type="text/css" href="styles.css" />\n'
        "</head>\n"
        "<body>\n"
        '  <div class="title-page" style="text-align:center; padding:2.5em 1em;">\n'
        f'    <h1 style="text-align:center;">{html.escape(title)}</h1>\n'
        f'    <p class="author" style="text-align:center;">{html.escape(author)}</p>\n'
        f'    <p class="meta" style="text-align:center;">Mobile Edition · {epub_pages} pages (from {source_pages} source pages)</p>\n'
        "  </div>\n"
        "</body>\n"
        "</html>\n"
    )


def _render_nav_xhtml(
    title: str,
    dc_lang: str,
    mappings: list[PageMappingEntry],
    epub_page_count: int,
) -> str:
    # Build TOC linking each source page to its starting EPUB page (keeps phone navigation super useful!)
    items = ['<li><a href="title.xhtml">Title Page</a></li>']
    for m in mappings:
        fname = f"page_{m.epub_start:04d}.xhtml"
        label = f"Source Page {m.source_page} ({m.epub_label})"
        items.append(f'<li><a href="{fname}">{html.escape(label)}</a></li>')

    # EPUB 3 page-list for reader page jumps
    page_list_items = [
        f'<li><a href="page_{i:04d}.xhtml">{i}</a></li>'
        for i in range(1, epub_page_count + 1)
    ]

    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<!DOCTYPE html>\n'
        f'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="{html.escape(dc_lang)}" lang="{html.escape(dc_lang)}">\n'
        "<head>\n"
        '  <meta charset="utf-8" />\n'
        f"  <title>Contents — {html.escape(title)}</title>\n"
        '  <link rel="stylesheet" type="text/css" href="styles.css" />\n'
        "</head>\n"
        "<body>\n"
        '  <nav epub:type="toc" id="toc">\n'
        "    <h1>Contents</h1>\n"
        '    <ol class="toc-list">\n      '
        + "\n      ".join(items)
        + "\n    </ol>\n"
        "  </nav>\n"
        '  <nav epub:type="page-list" id="page-list" hidden="hidden">\n'
        "    <ol>\n      "
        + "\n      ".join(page_list_items)
        + "\n    </ol>\n"
        "  </nav>\n"
        "</body>\n"
        "</html>\n"
    )


def _render_toc_ncx(book_id: str, title: str, mappings: list[PageMappingEntry]) -> str:
    nav_points = [
        '<navPoint id="nav-title" playOrder="1">'
        "<navLabel><text>Title Page</text></navLabel>"
        '<content src="title.xhtml"/>'
        "</navPoint>"
    ]
    for idx, m in enumerate(mappings, start=2):
        fname = f"page_{m.epub_start:04d}.xhtml"
        label = html.escape(f"Source Page {m.source_page} ({m.epub_label})")
        nav_points.append(
            f'<navPoint id="nav-{idx}" playOrder="{idx}">'
            f"<navLabel><text>{label}</text></navLabel>"
            f'<content src="{fname}"/>'
            "</navPoint>"
        )
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">\n'
        "  <head>\n"
        f'    <meta name="dtb:uid" content="{html.escape(book_id)}" />\n'
        '    <meta name="dtb:depth" content="1" />\n'
        '    <meta name="dtb:totalPageCount" content="0" />\n'
        '    <meta name="dtb:maxPageNumber" content="0" />\n'
        "  </head>\n"
        f"  <docTitle><text>{html.escape(title)}</text></docTitle>\n"
        "  <navMap>\n    "
        + "\n    ".join(nav_points)
        + "\n  </navMap>\n"
        "</ncx>\n"
    )


def _render_package_opf(
    book_id: str,
    title: str,
    author: str,
    dc_lang: str,
    epub_page_count: int,
) -> str:
    modified = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = [
        '<item id="css" href="styles.css" media-type="text/css" />',
        '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav" />',
        '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml" />',
        '<item id="title" href="title.xhtml" media-type="application/xhtml+xml" />',
    ]
    spine = ['<itemref idref="title" />']
    for i in range(1, epub_page_count + 1):
        manifest.append(
            f'<item id="p{i:04d}" href="page_{i:04d}.xhtml" media-type="application/xhtml+xml" />'
        )
        spine.append(f'<itemref idref="p{i:04d}" />')

    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="bookid">\n'
        '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
        f'    <dc:identifier id="bookid">{html.escape(book_id)}</dc:identifier>\n'
        f"    <dc:title>{html.escape(title)}</dc:title>\n"
        f"    <dc:creator>{html.escape(author)}</dc:creator>\n"
        f"    <dc:language>{html.escape(dc_lang)}</dc:language>\n"
        f'    <meta property="dcterms:modified">{modified}</meta>\n'
        "  </metadata>\n"
        "  <manifest>\n    "
        + "\n    ".join(manifest)
        + "\n  </manifest>\n"
        '  <spine toc="ncx">\n    '
        + "\n    ".join(spine)
        + "\n  </spine>\n"
        "</package>\n"
    )


def _infer_dc_language(raw_text: str, requested: str | None) -> str:
    if requested and requested.strip():
        low = requested.strip().lower()
        return _DC_LANG_MAP.get(low, requested.strip())
    det = detect_languages_from_text(raw_text[:6000])
    primary = det.languages[0] if det.languages else "eng"
    return _DC_LANG_MAP.get(primary, "en")


def build_epub_from_text_files(
    txt_paths: list[str | Path],
    options: EpubBuildOptions,
) -> EpubBuildResult:
    """Convert one or more ordered .txt book files into a single mobile EPUB 3 + page-mapping log."""
    if not txt_paths:
        raise ValueError("No input text files provided for EPUB conversion.")

    resolved_paths: list[Path] = []
    raw_chunks: list[str] = []
    all_source_pages: list[SourcePage] = []

    for p in txt_paths:
        tp = Path(p).expanduser().resolve()
        if not tp.is_file():
            raise FileNotFoundError(f"Text file not found: {tp}")
        resolved_paths.append(tp)
        chunk_text = tp.read_text(encoding="utf-8", errors="replace")
        raw_chunks.append(chunk_text)
        all_source_pages.extend(parse_source_text_pages(chunk_text))

    if not all_source_pages:
        raise ValueError("No readable text found in input text file(s).")

    first_txt = resolved_paths[0]
    combined_sample = "\n\n".join(c[:3000] for c in raw_chunks)[:8000]
    title = (options.title or "").strip() or first_txt.stem.replace("_", " ").strip()
    author = (options.author or "Unknown").strip() or "Unknown"
    dc_lang = _infer_dc_language(combined_sample, options.language)

    epub_pages, mappings = paginate_source_pages(
        all_source_pages,
        max_chars_per_page=max(300, int(options.max_chars_per_page)),
        max_lines_per_page=max(10, int(options.max_lines_per_page)),
        chars_per_mobile_line=max(24, int(options.chars_per_mobile_line)),
        flow_pages=options.flow_pages,
        highlight_mantras=options.highlight_mantras,
    )
    if not epub_pages:
        raise ValueError("Pagination produced zero EPUB pages.")

    epub_path = (
        Path(options.output_path).expanduser().resolve()
        if options.output_path
        else first_txt.with_suffix(".epub")
    )
    epub_path.parent.mkdir(parents=True, exist_ok=True)

    map_log_path = (
        Path(options.map_log_path).expanduser().resolve()
        if options.map_log_path
        else epub_path.with_name(f"{epub_path.stem}_page_map.txt")
    )
    map_log_path.parent.mkdir(parents=True, exist_ok=True)

    book_id = f"urn:uuid:{uuid.uuid4()}"

    container_xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
        "  <rootfiles>\n"
        '    <rootfile full-path="OEBPS/package.opf" media-type="application/oebps-package+xml" />\n'
        "  </rootfiles>\n"
        "</container>\n"
    )

    with zipfile.ZipFile(epub_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # EPUB spec requires 'mimetype' to be first and uncompressed
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container_xml.encode("utf-8"))
        zf.writestr("OEBPS/styles.css", MOBILE_CSS.encode("utf-8"))
        zf.writestr(
            "OEBPS/package.opf",
            _render_package_opf(book_id, title, author, dc_lang, len(epub_pages)).encode("utf-8"),
        )
        zf.writestr(
            "OEBPS/nav.xhtml",
            _render_nav_xhtml(title, dc_lang, mappings, len(epub_pages)).encode("utf-8"),
        )
        zf.writestr(
            "OEBPS/toc.ncx",
            _render_toc_ncx(book_id, title, mappings).encode("utf-8"),
        )
        zf.writestr(
            "OEBPS/title.xhtml",
            _render_title_xhtml(title, author, dc_lang, len(mappings), len(epub_pages)).encode("utf-8"),
        )
        for ep in epub_pages:
            xhtml = _render_epub_page_xhtml(
                ep,
                book_title=title,
                dc_lang=dc_lang,
                include_page_number_footer=options.include_page_number_footer,
            )
            zf.writestr(f"OEBPS/page_{ep.epub_page_number:04d}.xhtml", xhtml.encode("utf-8"))

    log_text = build_page_map_log(
        txt_paths=resolved_paths,
        epub_path=epub_path,
        mappings=mappings,
        total_epub_pages=len(epub_pages),
        max_chars=options.max_chars_per_page,
        max_lines=options.max_lines_per_page,
    )
    map_log_path.write_text(log_text, encoding="utf-8", newline="\n")

    split_count = sum(1 for m in mappings if m.epub_end > m.epub_start)
    warnings: list[str] = []
    if split_count:
        warnings.append(
            f"{split_count} source page(s) were longer than one mobile screen and split across "
            f"multiple EPUB pages. Review mapping log: {map_log_path.name}"
        )

    return EpubBuildResult(
        epub_path=str(epub_path),
        map_log_path=str(map_log_path),
        title=title,
        author=author,
        language=dc_lang,
        source_page_count=len(mappings),
        epub_page_count=len(epub_pages),
        split_source_pages=split_count,
        mappings=mappings,
        warnings=warnings,
    )


def build_epub_from_text(options: EpubBuildOptions) -> EpubBuildResult:
    """Convert a single .txt book file into a mobile-optimized EPUB 3 + page-mapping log."""
    return build_epub_from_text_files([options.txt_path], options)
