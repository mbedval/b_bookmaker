"""FastAPI backend for b_bookmaker web application."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import __version__
from ..analyzer import analyze_pdf, suggest_default_output_path
from ..epub_builder import (
    EpubBuildOptions,
    build_epub_from_text,
    build_epub_from_text_files,
    list_text_files,
)
from ..extractor import extract_pdf_to_text
from ..languages import normalize_languages
from ..models import (
    ExtractionMode,
    ExtractionOptions,
    ExtractionSummary,
    OCRBackendType,
    ProgressEvent,
)
from ..ocr.factory import get_system_ocr_status

STATIC_DIR = Path(__file__).parent / "static"


def _default_jobs_root() -> Path:
    env_dir = os.environ.get("BOOKMAKER_DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path.cwd() / ".bookmaker_jobs").resolve()


def _safe_filename(name: str, fallback: str = "book_draft.txt") -> str:
    base = Path(name).name.strip()
    if not base:
        return fallback
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", base)
    return cleaned or fallback


@dataclass
class UploadedDocument:
    doc_id: str
    file_path: Path
    file_name: str
    total_pages: int
    analysis: dict[str, Any]
    created_at: float = field(default_factory=time.time)


@dataclass
class ExtractionJob:
    job_id: str
    doc_id: str
    file_name: str
    output_path: Path
    output_name: str
    status: str = "queued"  # queued | running | completed | cancelled | failed
    error: str | None = None
    latest_progress: dict[str, Any] | None = None
    history_events: list[dict[str, Any]] = field(default_factory=list)
    summary: dict[str, Any] | None = None
    created_at: float = field(default_factory=time.time)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    condition: threading.Condition = field(default_factory=threading.Condition)

    def push_event(self, event: dict[str, Any]) -> None:
        with self.condition:
            self.latest_progress = event
            # Keep a compact recent event log for live feed
            if len(self.history_events) >= 500:
                self.history_events.pop(0)
            self.history_events.append(event)
            self.condition.notify_all()

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "doc_id": self.doc_id,
            "file_name": self.file_name,
            "output_name": self.output_name,
            "output_path": str(self.output_path),
            "status": self.status,
            "error": self.error,
            "latest_progress": self.latest_progress,
            "summary": self.summary,
            "created_at": self.created_at,
        }


class JobStore:
    def __init__(self, root_dir: Path | None = None):
        self.root_dir = root_dir or _default_jobs_root()
        self.uploads_dir = self.root_dir / "uploads"
        self.outputs_dir = self.root_dir / "outputs"
        self.epub_dir = self.root_dir / "epub"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.epub_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.docs: dict[str, UploadedDocument] = {}
        self.jobs: dict[str, ExtractionJob] = {}
        self.epubs: dict[str, dict[str, Any]] = {}

    def register_doc(self, file_path: Path, analysis: dict[str, Any]) -> UploadedDocument:
        doc_id = uuid.uuid4().hex[:12]
        entry = UploadedDocument(
            doc_id=doc_id,
            file_path=file_path,
            file_name=analysis["file_name"],
            total_pages=analysis["total_pages"],
            analysis=analysis,
        )
        with self._lock:
            self.docs[doc_id] = entry
        return entry

    def get_doc(self, doc_id: str) -> UploadedDocument | None:
        with self._lock:
            return self.docs.get(doc_id)

    def create_job(self, doc: UploadedDocument, output_path: Path, output_name: str) -> ExtractionJob:
        job_id = uuid.uuid4().hex[:12]
        job = ExtractionJob(
            job_id=job_id,
            doc_id=doc.doc_id,
            file_name=doc.file_name,
            output_path=output_path,
            output_name=output_name,
        )
        with self._lock:
            self.jobs[job_id] = job
        return job

    def get_job(self, job_id: str) -> ExtractionJob | None:
        with self._lock:
            return self.jobs.get(job_id)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            items = sorted(self.jobs.values(), key=lambda j: j.created_at, reverse=True)
            return [j.to_dict() for j in items[:50]]


class StartJobRequest(BaseModel):
    doc_id: str
    languages: list[str] = Field(default_factory=lambda: ["eng"])
    start_page: int = Field(default=1, ge=1)
    end_page: Optional[int] = Field(default=None, ge=1)
    mode: ExtractionMode = ExtractionMode.AUTO
    backend: OCRBackendType = OCRBackendType.AUTO
    dpi: int = Field(default=300, ge=120, le=600)
    include_page_markers: bool = True
    include_header: bool = False
    highlight_bold: bool = True
    preprocess_images: bool = True
    append_to_job_id: Optional[str] = None
    output_name: Optional[str] = None


class UpdateOutputRequest(BaseModel):
    content: str


def create_app(data_dir: Path | None = None, backend_override=None) -> FastAPI:
    store = JobStore(root_dir=data_dir)
    web_app = FastAPI(title="b_bookmaker", version=__version__)
    web_app.state.store = store
    web_app.state.backend_override = backend_override

    @web_app.get("/api/system")
    async def api_system() -> dict[str, Any]:
        status = get_system_ocr_status()
        status["version"] = __version__
        status["data_dir"] = str(store.root_dir)
        return status

    @web_app.post("/api/analyze")
    async def api_analyze(
        file: Optional[UploadFile] = File(default=None),
        local_path: Optional[str] = Form(default=None),
        samples: int = Form(default=5),
        probe_ocr: bool = Form(default=True),
    ) -> dict[str, Any]:
        if file is not None and file.filename:
            if not file.filename.lower().endswith(".pdf"):
                raise HTTPException(status_code=400, detail="Please select a valid .pdf file.")
            safe_name = _safe_filename(file.filename, "book.pdf")
            dest_path = store.uploads_dir / f"{uuid.uuid4().hex[:8]}_{safe_name}"
            with dest_path.open("wb") as out:
                shutil.copyfileobj(file.file, out)
            target_path = dest_path
            display_name = file.filename
        elif local_path and local_path.strip():
            candidate = Path(local_path.strip().strip('"')).expanduser().resolve()
            if not candidate.exists():
                raise HTTPException(status_code=404, detail=f"Path not found: {candidate}")
            if candidate.is_file() and candidate.suffix.lower() != ".pdf":
                raise HTTPException(
                    status_code=400,
                    detail="Specified local path must be a .pdf file or a folder containing page images.",
                )
            target_path = candidate
            display_name = candidate.name
        else:
            raise HTTPException(
                status_code=400,
                detail="Provide a PDF upload, a local .pdf path, or a local image folder path.",
            )

        try:
            analysis = await asyncio.to_thread(
                analyze_pdf,
                target_path,
                max_samples=max(1, min(samples, 15)),
                probe_ocr_if_scanned=probe_ocr,
                backend_override=web_app.state.backend_override,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to analyze PDF: {exc}")

        payload = analysis.to_dict()
        payload["file_name"] = display_name
        doc_entry = store.register_doc(target_path, payload)
        suggested_name = suggest_default_output_path(
            display_name, 1, analysis.total_pages, analysis.total_pages
        ).name
        return {
            "doc_id": doc_entry.doc_id,
            "analysis": payload,
            "suggested_output_name": suggested_name,
        }

    @web_app.post("/api/jobs")
    async def api_start_job(req: StartJobRequest) -> dict[str, Any]:
        doc = store.get_doc(req.doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Document session not found. Please analyze the PDF again.")
        if doc.total_pages <= 0:
            raise HTTPException(status_code=400, detail="PDF has 0 pages.")

        try:
            languages = normalize_languages(req.languages)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        end_page = req.end_page if req.end_page is not None else doc.total_pages
        if req.start_page > doc.total_pages:
            raise HTTPException(
                status_code=400,
                detail=f"start_page ({req.start_page}) exceeds total pages ({doc.total_pages}).",
            )
        if end_page < req.start_page:
            raise HTTPException(
                status_code=400,
                detail=f"end_page ({end_page}) cannot be less than start_page ({req.start_page}).",
            )
        end_page = min(end_page, doc.total_pages)

        append_mode = False
        if req.append_to_job_id:
            prev_job = store.get_job(req.append_to_job_id)
            if not prev_job:
                raise HTTPException(status_code=404, detail="Previous job to append to was not found.")
            output_path = prev_job.output_path
            output_name = prev_job.output_name
            append_mode = True
        else:
            default_name = suggest_default_output_path(
                doc.file_name, req.start_page, end_page, doc.total_pages
            ).name
            output_name = _safe_filename(req.output_name or default_name, default_name)
            if not output_name.lower().endswith(".txt"):
                output_name += ".txt"
            output_path = store.outputs_dir / f"{uuid.uuid4().hex[:8]}_{output_name}"

        job = store.create_job(doc, output_path=output_path, output_name=output_name)

        options = ExtractionOptions(
            pdf_path=str(doc.file_path),
            output_path=str(output_path),
            languages=languages,
            start_page=req.start_page,
            end_page=end_page,
            mode=req.mode,
            backend=req.backend,
            dpi=req.dpi,
            include_page_markers=req.include_page_markers,
            include_header=req.include_header,
            strip_headers_footers=not req.include_header,
            highlight_bold=req.highlight_bold,
            append=append_mode,
            preprocess_images=req.preprocess_images,
        )

        def _worker() -> None:
            job.status = "running"
            try:
                def _on_progress(event: ProgressEvent) -> None:
                    job.push_event(event.to_dict())

                summary: ExtractionSummary = extract_pdf_to_text(
                    options,
                    progress_callback=_on_progress,
                    cancel_event=job.cancel_event,
                    backend_override=web_app.state.backend_override,
                )
                with job.condition:
                    job.summary = summary.to_dict()
                    job.status = "cancelled" if summary.cancelled else "completed"
                    job.condition.notify_all()
            except Exception as exc:
                with job.condition:
                    job.error = str(exc)
                    job.status = "failed"
                    job.push_event(
                        {
                            "page_number": req.start_page,
                            "completed_pages": 0,
                            "total_pages": end_page - req.start_page + 1,
                            "percent": 0.0,
                            "method": "error",
                            "elapsed_seconds": 0.0,
                            "avg_seconds_per_page": 0.0,
                            "eta_seconds": None,
                            "total_words": 0,
                            "total_chars": 0,
                            "direct_pages": 0,
                            "ocr_pages": 0,
                            "empty_pages": 0,
                            "error_pages": 1,
                            "avg_ocr_confidence": None,
                            "message": f"Error: {exc}",
                            "done": True,
                            "cancelled": False,
                            "output_path": str(output_path),
                            "warning": str(exc),
                        }
                    )
                    job.condition.notify_all()

        thread = threading.Thread(target=_worker, daemon=True, name=f"bookmaker-job-{job.job_id}")
        thread.start()

        return job.to_dict()

    @web_app.get("/api/jobs")
    async def api_list_jobs() -> dict[str, Any]:
        return {"jobs": store.list_jobs()}

    @web_app.get("/api/jobs/{job_id}")
    async def api_get_job(job_id: str) -> dict[str, Any]:
        job = store.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        return job.to_dict()

    @web_app.post("/api/jobs/{job_id}/cancel")
    async def api_cancel_job(job_id: str) -> dict[str, Any]:
        job = store.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        job.cancel_event.set()
        return {"job_id": job_id, "cancel_requested": True, "status": job.status}

    @web_app.get("/api/jobs/{job_id}/events")
    async def api_job_events(job_id: str):
        job = store.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")

        async def _event_stream():
            last_idx = 0
            while True:
                def _wait_for_update(idx: int):
                    with job.condition:
                        if idx < len(job.history_events):
                            batch = list(job.history_events[idx:])
                            return batch, len(job.history_events), job.status, job.summary, job.error
                        if job.status in ("completed", "cancelled", "failed"):
                            return [], idx, job.status, job.summary, job.error
                        job.condition.wait(timeout=1.0)
                        batch = list(job.history_events[idx:])
                        return batch, len(job.history_events), job.status, job.summary, job.error

                batch, new_idx, status, summary, error = await asyncio.to_thread(_wait_for_update, last_idx)
                for ev in batch:
                    yield f"event: progress\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
                last_idx = new_idx

                if status in ("completed", "cancelled", "failed") and last_idx >= len(job.history_events):
                    payload = {"status": status, "summary": summary, "error": error}
                    yield f"event: finished\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                    break

                if not batch:
                    # Keep-alive heartbeat comment
                    yield ": keep-alive\n\n"

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @web_app.get("/api/jobs/{job_id}/output")
    async def api_get_output(job_id: str):
        job = store.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        if not job.output_path.exists():
            return JSONResponse({"content": "", "output_name": job.output_name, "bytes": 0})
        content = job.output_path.read_text(encoding="utf-8", errors="replace")
        return {
            "job_id": job.job_id,
            "output_name": job.output_name,
            "content": content,
            "bytes": job.output_path.stat().st_size,
        }

    @web_app.put("/api/jobs/{job_id}/output")
    async def api_update_output(job_id: str, req: UpdateOutputRequest):
        job = store.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        job.output_path.write_text(req.content, encoding="utf-8", newline="\n")
        return {
            "job_id": job.job_id,
            "output_name": job.output_name,
            "saved": True,
            "bytes": job.output_path.stat().st_size,
        }

    @web_app.get("/api/jobs/{job_id}/download")
    async def api_download_output(job_id: str):
        job = store.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        if not job.output_path.exists():
            raise HTTPException(status_code=404, detail="Output file not generated yet.")
        return FileResponse(
            path=str(job.output_path),
            media_type="text/plain; charset=utf-8",
            filename=job.output_name,
        )

    @web_app.post("/api/epub")
    async def api_build_epub(
        file: Optional[UploadFile] = File(default=None),
        local_path: Optional[str] = Form(default=None),
        job_id: Optional[str] = Form(default=None),
        title: Optional[str] = Form(default=None),
        author: str = Form(default="Unknown"),
        language: Optional[str] = Form(default=None),
        max_chars: int = Form(default=2200),
        max_lines: int = Form(default=42),
        flow_pages: bool = Form(default=True),
        include_page_numbers: bool = Form(default=True),
        highlight_mantras: bool = Form(default=True),
    ) -> dict[str, Any]:
        if job_id and job_id.strip():
            job = store.get_job(job_id.strip())
            if not job or not job.output_path.exists():
                raise HTTPException(status_code=404, detail="Job draft text file not found.")
            target_txts = [job.output_path]
            base_name = Path(job.output_name).stem
        elif file is not None and file.filename:
            safe_name = _safe_filename(file.filename, "book.txt")
            dest = store.uploads_dir / f"{uuid.uuid4().hex[:8]}_{safe_name}"
            with dest.open("wb") as out:
                shutil.copyfileobj(file.file, out)
            target_txts = [dest]
            base_name = Path(file.filename).stem
        elif local_path and local_path.strip():
            candidate = Path(local_path.strip().strip('"')).expanduser().resolve()
            if not candidate.exists():
                raise HTTPException(status_code=404, detail=f"Path not found: {candidate}")
            if candidate.is_dir():
                target_txts = list_text_files(candidate)
                if not target_txts:
                    raise HTTPException(
                        status_code=400,
                        detail=f"No .txt files found in folder: {candidate}",
                    )
                base_name = candidate.name
            else:
                target_txts = [candidate]
                base_name = candidate.stem
        else:
            raise HTTPException(
                status_code=400,
                detail="Provide a .txt file upload, a local .txt file/folder path, or a completed job_id.",
            )

        epub_id = uuid.uuid4().hex[:12]
        epub_filename = _safe_filename(f"{base_name}.epub", "book.epub")
        map_filename = _safe_filename(f"{base_name}_page_map.txt", "book_page_map.txt")
        epub_out = store.epub_dir / f"{epub_id}_{epub_filename}"
        map_out = store.epub_dir / f"{epub_id}_{map_filename}"

        options = EpubBuildOptions(
            txt_path=str(target_txts[0]),
            output_path=str(epub_out),
            map_log_path=str(map_out),
            title=(title or "").strip() or base_name.replace("_", " "),
            author=author or "Unknown",
            language=(language or "").strip() or None,
            max_chars_per_page=max(300, min(max_chars, 6000)),
            max_lines_per_page=max(10, min(max_lines, 100)),
            flow_pages=flow_pages,
            include_page_number_footer=include_page_numbers,
            highlight_mantras=highlight_mantras,
        )

        try:
            result = await asyncio.to_thread(build_epub_from_text_files, target_txts, options)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to build EPUB: {exc}")

        payload = result.to_dict()
        payload["epub_id"] = epub_id
        payload["epub_name"] = epub_filename
        payload["map_name"] = map_filename
        with store._lock:
            store.epubs[epub_id] = {
                "epub_path": epub_out,
                "map_path": map_out,
                "epub_name": epub_filename,
                "map_name": map_filename,
                "meta": payload,
            }
        return payload

    @web_app.get("/api/epub/{epub_id}/download")
    async def api_download_epub(epub_id: str):
        with store._lock:
            entry = store.epubs.get(epub_id)
        if not entry or not entry["epub_path"].exists():
            raise HTTPException(status_code=404, detail="EPUB file not found.")
        return FileResponse(
            path=str(entry["epub_path"]),
            media_type="application/epub+zip",
            filename=entry["epub_name"],
        )

    @web_app.get("/api/epub/{epub_id}/map")
    async def api_download_epub_map(epub_id: str):
        with store._lock:
            entry = store.epubs.get(epub_id)
        if not entry or not entry["map_path"].exists():
            raise HTTPException(status_code=404, detail="Page mapping log not found.")
        return FileResponse(
            path=str(entry["map_path"]),
            media_type="text/plain; charset=utf-8",
            filename=entry["map_name"],
        )

    if STATIC_DIR.is_dir():
        web_app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

        @web_app.get("/")
        async def index():
            return FileResponse(str(STATIC_DIR / "index.html"))
    else:
        @web_app.get("/")
        async def index_fallback():
            return PlainTextResponse("b_bookmaker API is running. Static UI directory not found.")

    return web_app


app = create_app()
