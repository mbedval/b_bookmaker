"""Automated test suite for b_bookmaker."""

from __future__ import annotations

import io
import threading
import time
from pathlib import Path
from typing import Iterable

import pymupdf as fitz
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from typer.testing import CliRunner

from bookmaker.analyzer import analyze_pdf, choose_sample_pages
from bookmaker.cli import app as cli_app
from bookmaker.extractor import extract_pdf_to_text
from bookmaker.languages import (
    detect_languages_from_text,
    normalize_languages,
    resolve_tesseract_langs,
)
from bookmaker.models import (
    DocumentType,
    ExtractionMode,
    ExtractionOptions,
    LanguageCode,
    OCRResult,
    ProgressEvent,
)
from bookmaker.ocr.base import OCRBackend
from bookmaker.web.app import create_app


class FakeOCRBackend(OCRBackend):
    name = "fake_ocr"

    def __init__(self, text_by_call: list[str] | None = None, delay: float = 0.0):
        self._texts = text_by_call or ["Mocked OCR text for scanned page."]
        self._idx = 0
        self._delay = delay
        self.calls = 0

    def is_available(self) -> bool:
        return True

    def available_languages(self) -> set[str]:
        return {"eng", "hin", "san", "lat"}

    def unavailable_reason(self) -> str | None:
        return None

    def recognize(
        self,
        image: Image.Image,
        languages: Iterable[str],
        preprocess: bool = True,
        strip_headers_footers: bool = False,
        highlight_bold: bool = True,
    ) -> OCRResult:
        if self._delay:
            time.sleep(self._delay)
        txt = self._texts[min(self._idx, len(self._texts) - 1)]
        self._idx += 1
        self.calls += 1
        return OCRResult(
            text=txt,
            confidence=91.5,
            engine=self.name,
            language_codes="+".join(languages),
            warnings=[],
        )


def _make_blank_png_bytes(width: int = 400, height: int = 500, label: str = "SCAN") -> bytes:
    img = Image.new("RGB", (width, height), color=(250, 248, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, width - 20, height - 20], outline=(40, 40, 40), width=2)
    draw.text((40, 80), label, fill=(20, 20, 20))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _create_direct_pdf(path: Path, pages: list[str]) -> Path:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 72), text, fontsize=12)
    doc.save(str(path))
    doc.close()
    return path


def _create_scanned_pdf(path: Path, num_pages: int = 3) -> Path:
    doc = fitz.open()
    png = _make_blank_png_bytes()
    for i in range(num_pages):
        page = doc.new_page(width=595, height=842)
        page.insert_image(page.rect, stream=png)
    doc.save(str(path))
    doc.close()
    return path


def _create_hybrid_pdf(path: Path) -> Path:
    doc = fitz.open()
    # Page 1: direct text
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text(
        (72, 72),
        "Chapter One: Introduction to classical Indian literature and manuscript retrieval. "
        "This page contains direct selectable digital text with enough characters to skip OCR.",
        fontsize=12,
    )
    # Page 2: scanned image only
    p2 = doc.new_page(width=595, height=842)
    p2.insert_image(p2.rect, stream=_make_blank_png_bytes(label="SCANNED PAGE 2"))
    # Page 3: direct text
    p3 = doc.new_page(width=595, height=842)
    p3.insert_text(
        (72, 72),
        "Chapter Two: Continuation of the book with selectable English text and notes "
        "that can be retrieved immediately without invoking the OCR engine.",
        fontsize=12,
    )
    doc.save(str(path))
    doc.close()
    return path


# ---------------- Language Detection Tests ---------------- #

def test_detect_english():
    sample = (
        "This is a chapter from an English book about ancient literature and translation. "
        "The text is clearly written in standard Latin script with no diacritics."
    )
    res = detect_languages_from_text(sample)
    assert res.languages == [LanguageCode.ENG.value]
    assert res.confidence >= 0.7


def test_detect_hindi_devanagari():
    sample = (
        "यह पुस्तक भारतीय साहित्य के इतिहास के बारे में है। इसमें अनेक महत्वपूर्ण अध्यायों "
        "का समावेश किया गया है और सभी पाठकों के लिए यह बहुत उपयोगी है। यह बात स्पष्ट नहीं थी "
        "कि वे कब वापस आएंगे और अपने काम को पूरा करेंगे।"
    )
    res = detect_languages_from_text(sample)
    assert LanguageCode.HIN.value in res.languages
    assert res.languages[0] == LanguageCode.HIN.value


def test_detect_sanskrit_devanagari():
    sample = (
        "अथ श्रीमद्भगवद्गीता प्रथमः अध्यायः। धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः। "
        "इति अस्ति भवति तथा यथा तत्र सर्वम् तत् यत् एवम् नमः श्री कृष्णाय उवाच। "
        "यस्मात् तस्मात् नमो भगवते वासुदेवाय स्वाहा।"
    )
    res = detect_languages_from_text(sample)
    assert LanguageCode.SAN.value in res.languages
    assert res.languages[0] == LanguageCode.SAN.value


def test_detect_sanskrit_iast():
    sample = (
        "om̐ namo bhagavate vāsudevāya. dharmakṣetre kurukṣetre samavetā yuyutsavaḥ. "
        "māmakāḥ pāṇḍavāś caiva kim akurvata sañjaya. karmany evādhikāras te mā phaleṣu kadācana."
    )
    res = detect_languages_from_text(sample)
    assert LanguageCode.SAN_IAST.value in res.languages
    assert res.iast_diacritic_count >= 10


def test_detect_bilingual_iast_and_english():
    sample = (
        "dharma-kṣetre kuru-kṣetre samavetā yuyutsavaḥ māmakāḥ pāṇḍavāś caiva kim akurvata sañjaya. "
        "Translation: O Sanjaya, assembled in the field of dharma and in the field of the Kurus, "
        "what did my sons and the sons of Pandu do? This chapter explains the context of the text."
    )
    res = detect_languages_from_text(sample)
    assert LanguageCode.SAN_IAST.value in res.languages
    assert LanguageCode.ENG.value in res.languages


def test_normalize_and_resolve_tesseract_langs():
    assert normalize_languages(["English", "sanskrit+iast"]) == ["eng", "san", "san_iast"]
    code_str, warnings = resolve_tesseract_langs(["san", "san_iast"], {"hin", "eng"})
    assert "hin" in code_str
    assert "eng" in code_str
    assert len(warnings) >= 1


def test_choose_sample_pages():
    assert choose_sample_pages(3) == [1, 2, 3]
    assert choose_sample_pages(200, max_samples=5) == [1, 2, 3, 100, 150]


# ---------------- Analyzer & Extractor Tests ---------------- #

def test_analyze_direct_scanned_and_hybrid(tmp_path: Path):
    direct_pdf = _create_direct_pdf(
        tmp_path / "direct.pdf",
        [
            "This book is an English edition with direct extractable digital text on page one.",
            "Page two also contains plenty of English text that should be retrieved without OCR.",
        ],
    )
    a_direct = analyze_pdf(direct_pdf, probe_ocr_if_scanned=False)
    assert a_direct.doc_type == DocumentType.DIRECT
    assert a_direct.recommended_mode == ExtractionMode.DIRECT
    assert a_direct.detected_languages == ["eng"]

    scanned_pdf = _create_scanned_pdf(tmp_path / "scanned.pdf", num_pages=2)
    fake = FakeOCRBackend(
        ["अथ श्रीमद्भगवद्गीता। धर्मक्षेत्रे कुरुक्षेत्रे इति अस्ति भवति नमः श्री उवाच।"]
    )
    a_scanned = analyze_pdf(scanned_pdf, backend_override=fake)
    assert a_scanned.doc_type == DocumentType.SCANNED
    assert a_scanned.recommended_mode == ExtractionMode.OCR
    assert a_scanned.ocr_probe_used is True
    assert "san" in a_scanned.detected_languages
    assert fake.calls >= 1

    hybrid_pdf = _create_hybrid_pdf(tmp_path / "hybrid.pdf")
    a_hybrid = analyze_pdf(hybrid_pdf, probe_ocr_if_scanned=False)
    assert a_hybrid.doc_type == DocumentType.HYBRID
    assert a_hybrid.recommended_mode == ExtractionMode.AUTO


def test_extract_hybrid_auto_uses_direct_and_ocr(tmp_path: Path):
    hybrid_pdf = _create_hybrid_pdf(tmp_path / "hybrid.pdf")
    out_txt = tmp_path / "out.txt"
    fake = FakeOCRBackend(["Scanned Sanskrit text: धर्मक्षेत्रे कुरुक्षेत्रे"])
    events: list[ProgressEvent] = []

    summary = extract_pdf_to_text(
        ExtractionOptions(
            pdf_path=str(hybrid_pdf),
            output_path=str(out_txt),
            languages=["eng", "san"],
            start_page=1,
            end_page=3,
            mode=ExtractionMode.AUTO,
        ),
        progress_callback=events.append,
        backend_override=fake,
    )

    assert summary.completed_pages == 3
    assert summary.direct_pages == 2
    assert summary.ocr_pages == 1
    assert summary.avg_ocr_confidence == 91.5
    assert fake.calls == 1
    assert events[-1].done is True
    assert events[-1].percent == 100.0

    content = out_txt.read_text(encoding="utf-8")
    assert "=== Page 1 ===" in content
    assert "=== Page 2 ===" in content
    assert "धर्मक्षेत्रे" in content
    assert "=== Page 3 ===" in content
    assert "[DIRECT]" not in content
    assert "[OCR:" not in content


def test_extract_page_range_and_append(tmp_path: Path):
    pdf = _create_direct_pdf(
        tmp_path / "book.pdf",
        [f"Page number {i} contains selectable book text for testing ranges." for i in range(1, 6)],
    )
    out = tmp_path / "range.txt"
    s1 = extract_pdf_to_text(
        ExtractionOptions(pdf_path=str(pdf), output_path=str(out), start_page=2, end_page=3)
    )
    assert s1.completed_pages == 2
    text1 = out.read_text(encoding="utf-8")
    assert "Page 2" in text1 and "Page 3" in text1
    assert "Page 1" not in text1 and "Page 4" not in text1

    s2 = extract_pdf_to_text(
        ExtractionOptions(pdf_path=str(pdf), output_path=str(out), start_page=4, end_page=5, append=True)
    )
    assert s2.completed_pages == 2
    text2 = out.read_text(encoding="utf-8")
    assert "Page 2" in text2 and "Page 5" in text2


def test_extract_cancellation_saves_partial_output(tmp_path: Path):
    pdf = _create_scanned_pdf(tmp_path / "big_scan.pdf", num_pages=4)
    out = tmp_path / "partial.txt"
    cancel = threading.Event()
    fake = FakeOCRBackend(["OCR page output"], delay=0.01)

    def on_progress(ev: ProgressEvent) -> None:
        if ev.completed_pages == 2:
            cancel.set()

    summary = extract_pdf_to_text(
        ExtractionOptions(
            pdf_path=str(pdf),
            output_path=str(out),
            mode=ExtractionMode.OCR,
        ),
        progress_callback=on_progress,
        cancel_event=cancel,
        backend_override=fake,
    )
    assert summary.cancelled is True
    assert summary.completed_pages == 2
    content = out.read_text(encoding="utf-8")
    assert "=== Page 1 ===" in content
    assert "=== Page 2 ===" in content
    assert "=== Page 3 ===" not in content
    assert "Extraction cancelled" in content


# ---------------- Web API Tests ---------------- #

def test_web_api_flow(tmp_path: Path):
    pdf = _create_hybrid_pdf(tmp_path / "web_book.pdf")
    fake = FakeOCRBackend(["Web OCR Sanskrit: नमः शिवाय"])
    web_app = create_app(data_dir=tmp_path / "jobs", backend_override=fake)
    client = TestClient(web_app)

    sys_resp = client.get("/api/system")
    assert sys_resp.status_code == 200
    assert "backends" in sys_resp.json()

    page_resp = client.get("/")
    assert page_resp.status_code == 200
    assert "b_bookmaker" in page_resp.text

    with pdf.open("rb") as fh:
        analyze_resp = client.post(
            "/api/analyze",
            files={"file": ("web_book.pdf", fh, "application/pdf")},
        )
    assert analyze_resp.status_code == 200
    data = analyze_resp.json()
    doc_id = data["doc_id"]
    assert data["analysis"]["total_pages"] == 3
    assert data["analysis"]["doc_type"] == "hybrid"

    job_resp = client.post(
        "/api/jobs",
        json={
            "doc_id": doc_id,
            "languages": ["eng", "san"],
            "start_page": 1,
            "end_page": 2,
            "mode": "auto",
            "output_name": "my_draft.txt",
        },
    )
    assert job_resp.status_code == 200
    job_id = job_resp.json()["job_id"]

    # Poll briefly until background worker finishes
    status = "running"
    for _ in range(50):
        st = client.get(f"/api/jobs/{job_id}").json()
        status = st["status"]
        if status in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.05)
    assert status == "completed"

    out_resp = client.get(f"/api/jobs/{job_id}/output")
    assert out_resp.status_code == 200
    content = out_resp.json()["content"]
    assert "=== Page 1 ===" in content
    assert "नमः शिवाय" in content

    # Edit draft in review editor
    edited = content + "\n[Manually verified!]\n"
    put_resp = client.put(f"/api/jobs/{job_id}/output", json={"content": edited})
    assert put_resp.status_code == 200
    assert put_resp.json()["saved"] is True

    dl_resp = client.get(f"/api/jobs/{job_id}/download")
    assert dl_resp.status_code == 200
    assert "[Manually verified!]" in dl_resp.text


# ---------------- CLI Tests ---------------- #

def test_cli_commands(tmp_path: Path):
    runner = CliRunner()
    pdf = _create_direct_pdf(
        tmp_path / "cli_book.pdf",
        [
            "Page one of the CLI test book with selectable English prose for extraction.",
            "Page two of the CLI test book with selectable English prose for extraction.",
            "Page three should be skipped when extracting pages 1 to 2.",
        ],
    )
    out = tmp_path / "cli_out.txt"

    r_ver = runner.invoke(cli_app, ["version"])
    assert r_ver.exit_code == 0
    assert "b_bookmaker" in r_ver.stdout

    r_doc = runner.invoke(cli_app, ["doctor"])
    assert r_doc.exit_code == 0

    r_ana = runner.invoke(cli_app, ["analyze", str(pdf), "--no-ocr-probe"])
    assert r_ana.exit_code == 0
    assert "DIRECT" in r_ana.stdout

    r_ext = runner.invoke(
        cli_app,
        ["extract", str(pdf), "--output", str(out), "--start", "1", "--end", "2", "--yes"],
    )
    assert r_ext.exit_code == 0
    assert out.exists()
    content = out.read_text(encoding="utf-8")
    assert "Page one" in content
    assert "Page two" in content
    assert "Page three" not in content


# ---------------- Header/Footer & Bold Mantra Tests ---------------- #

def test_page_number_detection():
    from bookmaker.layout import is_page_number_line

    for s in ["4", "- 12 -", "— 23 —", "[7]", "(१२)", "१२५", "पृष्ठ १२", "Page 42", "p. 9", "xii", "4 / 41"]:
        assert is_page_number_line(s), f"Expected page number: {s!r}"
    for s in ["अध्याय प्रथमः", "ॐ नमः शिवाय", "Chapter One: Mantra", "This is body text."]:
        assert not is_page_number_line(s), f"Should not be page number: {s!r}"


def test_direct_pdf_strips_headers_footers_and_spaces_bold_mantra(tmp_path: Path):
    pdf = tmp_path / "mantra_book.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    # Running header at very top (y=40 -> ~4.7%)
    page.insert_text((200, 40), "Mantra Mahayoga   4", fontname="helv", fontsize=10)
    # Normal body paragraph
    page.insert_text((72, 200), "This is normal introductory commentary explaining the practice.", fontname="helv", fontsize=12)
    # Bold mantra paragraph
    page.insert_text((72, 240), "OM NAMAH SHIVAYA HREEM SHREEM", fontname="hebo", fontsize=13)
    # Normal body paragraph after
    page.insert_text((72, 280), "After reciting the mantra, meditate quietly for a few moments.", fontname="helv", fontsize=12)
    # Footer page number at bottom (y=805 -> ~95.6%)
    page.insert_text((290, 805), "- 4 -", fontname="helv", fontsize=10)
    doc.save(str(pdf))
    doc.close()

    out_no_header = tmp_path / "no_header.txt"
    extract_pdf_to_text(
        ExtractionOptions(
            pdf_path=str(pdf),
            output_path=str(out_no_header),
            include_header=False,
            include_page_markers=False,
            highlight_bold=True,
        )
    )
    txt = out_no_header.read_text(encoding="utf-8")
    assert "b_bookmaker — Draft Text Extraction" not in txt
    assert "Mantra Mahayoga" not in txt
    assert "- 4 -" not in txt
    assert "This is normal introductory commentary" in txt
    assert "After reciting the mantra" in txt
    # Bold mantra must have extra blank line before and after (\n\n\n)
    assert "\n\n\nOM NAMAH SHIVAYA HREEM SHREEM\n\n\n" in txt

    out_with_header = tmp_path / "with_header.txt"
    extract_pdf_to_text(
        ExtractionOptions(
            pdf_path=str(pdf),
            output_path=str(out_with_header),
            include_header=True,
            include_page_markers=False,
            highlight_bold=True,
        )
    )
    txt_full = out_with_header.read_text(encoding="utf-8")
    assert "b_bookmaker — Draft Text Extraction" in txt_full
    assert "Mantra Mahayoga" in txt_full
    assert "- 4 -" in txt_full


def test_ocr_tsv_header_stripping_and_bold_detection():
    import numpy as np
    from bookmaker.ocr.tesseract_backend import _build_layout_text_from_tsv

    # Build a synthetic grayscale scan (1000px tall x 600px wide)
    arr = np.full((1000, 600), 245, dtype=np.uint8)
    # Header line at y=40..60 (thin strokes)
    for x in range(100, 300, 10):
        arr[40:60, x:x + 2] = 20
    # Normal lines at y=200, 260, 380, 440 (2px vertical bars -> ~20% ink density)
    for y in (200, 260, 380, 440):
        for x in range(80, 460, 10):
            arr[y:y + 24, x:x + 2] = 20
    # Bold mantra line at y=320 (6px vertical bars -> ~60% ink density!)
    for x in range(80, 460, 10):
        arr[320:344, x:x + 6] = 20
    # Footer page number at y=940..960
    for x in range(280, 320, 10):
        arr[940:960, x:x + 2] = 20

    img = Image.fromarray(arr, mode="L")
    data = {
        "text": [
            "RunningTitle",
            "normal", "line", "one",
            "normal", "line", "two",
            "BOLD", "MANTRA", "LINE",
            "normal", "line", "three",
            "normal", "line", "four",
            "12",
        ],
        "block_num": [1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 4, 4, 5],
        "par_num":   [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        "line_num":  [1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 2, 2, 2, 1],
        "left":      [100, 80, 180, 280, 80, 180, 280, 80, 180, 280, 80, 180, 280, 80, 180, 280, 280],
        "top":       [40, 200, 200, 200, 260, 260, 260, 320, 320, 320, 380, 380, 380, 440, 440, 440, 940],
        "width":     [200, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 40],
        "height":    [20, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 20],
    }

    text, stripped, bold_paras = _build_layout_text_from_tsv(
        prepared=img,
        data=data,
        strip_headers_footers=True,
        highlight_bold=True,
    )
    assert stripped == 2
    assert bold_paras == 1
    assert "RunningTitle" not in text
    assert "\n12" not in text
    assert "\n\n\nBOLD MANTRA LINE\n\n\n" in text


def test_cli_no_header_flag(tmp_path: Path):
    runner = CliRunner()
    pdf = tmp_path / "hdr.pdf"
    doc = fitz.open()
    p = doc.new_page(width=595, height=842)
    p.insert_text((200, 40), "Header Text 5", fontname="helv", fontsize=10)
    p.insert_text((72, 220), "Main chapter text that must be preserved accurately.", fontname="helv", fontsize=12)
    p.insert_text((290, 810), "5", fontname="helv", fontsize=10)
    doc.save(str(pdf))
    doc.close()

    out = tmp_path / "out_nh.txt"
    r = runner.invoke(cli_app, ["extract", str(pdf), "--output", str(out), "--no-header", "--yes"])
    assert r.exit_code == 0
    txt = out.read_text(encoding="utf-8")
    assert "Header Text" not in txt
    assert "Main chapter text" in txt
    assert "b_bookmaker — Draft Text Extraction" not in txt


def test_cli_non_interactive_and_pages_flag(tmp_path: Path):
    runner = CliRunner()
    pdf = _create_direct_pdf(
        tmp_path / "pages_book.pdf",
        [f"Body text on page {i} of the sample book." for i in range(1, 10)],
    )

    # -i n with no -p => all pages (1 to 9), no prompts, header default n
    out_all = tmp_path / "all.txt"
    r_all = runner.invoke(cli_app, ["extract", str(pdf), "-o", str(out_all), "-i", "n"])
    assert r_all.exit_code == 0
    txt_all = out_all.read_text(encoding="utf-8")
    assert "=== Page 1 ===" in txt_all and "=== Page 9 ===" in txt_all
    assert "b_bookmaker — Draft Text Extraction" not in txt_all

    # -i n -p 4 => only page 4
    out_single = tmp_path / "p4.txt"
    r_single = runner.invoke(cli_app, ["extract", str(pdf), "-o", str(out_single), "-i", "n", "-p", "4"])
    assert r_single.exit_code == 0
    txt_single = out_single.read_text(encoding="utf-8")
    assert "=== Page 4 ===" in txt_single
    assert "Body text on page 4" in txt_single
    assert "=== Page 3 ===" not in txt_single
    assert "=== Page 5 ===" not in txt_single

    # -i n -p 4-6 => pages 4 through 6
    out_rng = tmp_path / "p4_6.txt"
    r_rng = runner.invoke(cli_app, ["extract", str(pdf), "-o", str(out_rng), "-i", "n", "-p", "4-6"])
    assert r_rng.exit_code == 0
    txt_rng = out_rng.read_text(encoding="utf-8")
    assert "=== Page 4 ===" in txt_rng
    assert "=== Page 5 ===" in txt_rng
    assert "=== Page 6 ===" in txt_rng
    assert "=== Page 3 ===" not in txt_rng
    assert "=== Page 7 ===" not in txt_rng

    # Invalid range rejected cleanly
    r_bad = runner.invoke(cli_app, ["extract", str(pdf), "-i", "n", "-p", "8-4"])
    assert r_bad.exit_code != 0

    # Conflicting -p and --start rejected cleanly
    r_conflict = runner.invoke(cli_app, ["extract", str(pdf), "-i", "n", "-p", "2-4", "--start", "1"])
    assert r_conflict.exit_code != 0


