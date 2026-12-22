"""Automated tests for folder-of-images analysis and OCR extraction."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Iterable

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from typer.testing import CliRunner

from bookmaker.analyzer import analyze_pdf, suggest_default_output_path
from bookmaker.cli import app as cli_app
from bookmaker.extractor import extract_pdf_to_text
from bookmaker.image_sources import list_image_files
from bookmaker.models import (
    DocumentType,
    ExtractionMode,
    ExtractionOptions,
    OCRResult,
    ProgressEvent,
)
from bookmaker.ocr.base import OCRBackend
from bookmaker.web.app import create_app


class FakeFolderOCR(OCRBackend):
    name = "fake_img_ocr"

    def __init__(self, texts: list[str] | None = None):
        self._texts = texts or ["यह स्कैन किया हुआ हिंदी पाठ है।"]
        self._idx = 0
        self.calls: list[tuple[bool, bool]] = []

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
        self.calls.append((strip_headers_footers, highlight_bold))
        txt = self._texts[self._idx % len(self._texts)]
        self._idx += 1
        return OCRResult(
            text=txt,
            confidence=89.0,
            engine=self.name,
            language_codes="+".join(languages),
        )


def _make_image_folder(folder: Path, names: list[str]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        img = Image.new("RGB", (320, 420), color=(252, 250, 245))
        draw = ImageDraw.Draw(img)
        draw.text((20, 40), name, fill=(10, 10, 10))
        img.save(folder / name)
    # Also drop a non-image file that should be ignored
    (folder / "notes.txt").write_text("ignore me", encoding="utf-8")
    return folder


def test_list_image_files_natural_sort_and_ignores_non_images(tmp_path: Path):
    folder = _make_image_folder(
        tmp_path / "book_pages",
        ["page_10.png", "page_2.jpg", "page_1.png", "page_3.tiff"],
    )
    found = list_image_files(folder)
    assert [p.name for p in found] == ["page_1.png", "page_2.jpg", "page_3.tiff", "page_10.png"]


def test_suggest_output_path_for_folder_with_dot(tmp_path: Path):
    folder = tmp_path / "gita.v2"
    folder.mkdir()
    assert suggest_default_output_path(folder, 1, 5, 5).name == "gita.v2_draft.txt"
    assert suggest_default_output_path(folder, 2, 4, 5).name == "gita.v2_p2-4_draft.txt"


def test_analyze_and_extract_image_folder(tmp_path: Path):
    folder = _make_image_folder(
        tmp_path / "scans",
        ["p1.png", "p2.jpg", "p3.png", "p4.jpg"],
    )
    fake = FakeFolderOCR(
        [
            "अथ श्रीमद्भगवद्गीता। धर्मक्षेत्रे कुरुक्षेत्रे इति अस्ति भवति नमः श्री उवाच।",
            "Page two Sanskrit commentary.",
            "Page three mantra: ॐ नमः शिवाय।",
        ]
    )
    analysis = analyze_pdf(folder, backend_override=fake)
    assert analysis.doc_type == DocumentType.SCANNED
    assert analysis.recommended_mode == ExtractionMode.OCR
    assert analysis.total_pages == 4
    assert analysis.ocr_probe_used is True
    assert "san" in analysis.detected_languages

    out_txt = tmp_path / "scans_out.txt"
    events: list[ProgressEvent] = []
    extractor_fake = FakeFolderOCR(["Img1 text", "Img2 text", "Img3 text", "Img4 text"])
    summary = extract_pdf_to_text(
        ExtractionOptions(
            pdf_path=str(folder),
            output_path=str(out_txt),
            languages=["hin", "san"],
            start_page=2,
            end_page=3,
            mode=ExtractionMode.OCR,
            include_header=False,
        ),
        progress_callback=events.append,
        backend_override=extractor_fake,
    )
    assert summary.completed_pages == 2
    assert summary.ocr_pages == 2
    assert summary.avg_ocr_confidence == 89.0
    assert events[-1].done is True
    # header=n must propagate strip_headers_footers=True to image OCR!
    assert extractor_fake.calls == [(True, True), (True, True)]

    txt = out_txt.read_text(encoding="utf-8")
    assert "=== Page 2 ===" in txt
    assert "=== Page 3 ===" in txt
    assert "=== Page 1 ===" not in txt
    assert "=== Page 4 ===" not in txt


def test_extract_image_folder_cancellation(tmp_path: Path):
    folder = _make_image_folder(tmp_path / "big_imgs", [f"p{i}.png" for i in range(1, 5)])
    out_txt = tmp_path / "partial.txt"
    cancel = threading.Event()
    fake = FakeFolderOCR(["OCR line"])

    def on_progress(ev: ProgressEvent) -> None:
        if ev.completed_pages == 2:
            cancel.set()

    summary = extract_pdf_to_text(
        ExtractionOptions(pdf_path=str(folder), output_path=str(out_txt)),
        progress_callback=on_progress,
        cancel_event=cancel,
        backend_override=fake,
    )
    assert summary.cancelled is True
    assert summary.completed_pages == 2
    txt = out_txt.read_text(encoding="utf-8")
    assert "=== Page 1 ===" in txt and "=== Page 2 ===" in txt
    assert "=== Page 3 ===" not in txt


def test_web_api_analyze_and_extract_local_folder(tmp_path: Path):
    folder = _make_image_folder(tmp_path / "web_imgs", ["page_1.png", "page_2.png"])
    fake = FakeFolderOCR(["English book text from scanned folder image."])
    web_app = create_app(data_dir=tmp_path / "jobs", backend_override=fake)
    client = TestClient(web_app)

    ana = client.post("/api/analyze", data={"local_path": str(folder)})
    assert ana.status_code == 200
    data = ana.json()
    assert data["analysis"]["total_pages"] == 2
    assert data["analysis"]["doc_type"] == "scanned"

    job_resp = client.post(
        "/api/jobs",
        json={
            "doc_id": data["doc_id"],
            "languages": ["eng"],
            "start_page": 1,
            "end_page": 2,
            "mode": "ocr",
        },
    )
    assert job_resp.status_code == 200
    job_id = job_resp.json()["job_id"]
    status = "running"
    for _ in range(50):
        st = client.get(f"/api/jobs/{job_id}").json()
        status = st["status"]
        if status in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.05)
    assert status == "completed"
    out = client.get(f"/api/jobs/{job_id}/output").json()["content"]
    assert "=== Page 1 ===" in out and "=== Page 2 ===" in out


def test_cli_extract_image_folder_with_monkeypatched_backend(tmp_path: Path, monkeypatch):
    from bookmaker import image_sources

    folder = _make_image_folder(tmp_path / "cli_imgs", ["img_1.png", "img_2.png", "img_3.png"])
    fake = FakeFolderOCR(["CLI image text"])
    monkeypatch.setattr(image_sources, "get_backend", lambda pref="auto": fake)

    runner = CliRunner()
    out = tmp_path / "cli_img_out.txt"
    r = runner.invoke(cli_app, ["extract", str(folder), "-i", "n", "-p", "2-3", "-o", str(out)])
    assert r.exit_code == 0, r.stdout
    assert out.exists()
    txt = out.read_text(encoding="utf-8")
    assert "=== Page 2 ===" in txt and "=== Page 3 ===" in txt
    assert "=== Page 1 ===" not in txt
