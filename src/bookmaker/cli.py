"""Interactive CLI for b_bookmaker using Typer and Rich."""

from __future__ import annotations

import re
import signal
import sys
import threading
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape as rich_escape
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.table import Table

from . import __version__
from .analyzer import analyze_pdf, suggest_default_output_path
from .epub_builder import (
    EpubBuildOptions,
    build_epub_from_text,
    build_epub_from_text_files,
    list_text_files,
)
from .extractor import extract_pdf_to_text
from .languages import (
    LANGUAGE_PROFILES,
    format_languages_human,
    normalize_languages,
)
from .models import (
    ExtractionMode,
    ExtractionOptions,
    OCRBackendType,
    ProgressEvent,
)
from .ocr.factory import get_system_ocr_status
from .ocr.tesseract_backend import download_tessdata_best

app = typer.Typer(
    name="bookmaker",
    help="Draft book text retrieval from direct & scanned PDFs (English, Hindi, Sanskrit, IAST).",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def parse_page_range(spec: str, total_pages: int) -> tuple[int, int]:
    """Parse a page specification like '4' or '4-8' into (start_page, end_page)."""
    raw = spec.strip()
    m_single = re.fullmatch(r"(\d+)", raw)
    if m_single:
        p = int(m_single.group(1))
        if not (1 <= p <= total_pages):
            raise ValueError(f"Page {p} is out of range (1-{total_pages}).")
        return p, p

    m_range = re.fullmatch(r"(\d+)\s*-\s*(\d+)", raw)
    if m_range:
        start, end = int(m_range.group(1)), int(m_range.group(2))
        if start < 1 or start > total_pages:
            raise ValueError(f"Start page {start} is out of range (1-{total_pages}).")
        if end < start:
            raise ValueError(f"End page ({end}) cannot be less than start page ({start}).")
        end = min(end, total_pages)
        return start, end

    raise ValueError(f"Invalid page range '{spec}'. Use a single page (e.g. 4) or range (e.g. 4-8).")


def _parse_interactive_flag(value: str) -> bool:
    low = value.strip().lower()
    if low in ("y", "yes", "true", "1"):
        return True
    if low in ("n", "no", "false", "0"):
        return False
    raise ValueError(f"Invalid value '{value}' for -i/--interactive. Use 'y' or 'n'.")


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _render_analysis(analysis) -> None:
    table = Table(title="PDF Analysis Summary", show_header=False, border_style="cyan")
    table.add_column("Field", style="bold cyan", width=22)
    table.add_column("Value")

    table.add_row("File", f"{analysis.file_name} ({_format_size(analysis.file_size_bytes)})")
    table.add_row("Total Pages", str(analysis.total_pages))
    table.add_row("Sampled Pages", ", ".join(str(p) for p in analysis.sampled_pages))
    table.add_row("Document Type", f"[bold]{analysis.doc_type.value.upper()}[/bold]")
    table.add_row("Recommended Mode", f"[green]{analysis.recommended_mode.value}[/green]")
    lang_str = (
        f"{format_languages_human(analysis.detected_languages)} "
        f"({', '.join(analysis.detected_languages)}) — "
        f"{int(analysis.language_confidence * 100)}% confidence"
    )
    if analysis.ocr_probe_used:
        lang_str += " [dim](via OCR probe)[/dim]"
    table.add_row("Detected Languages", lang_str)
    table.add_row("Detection Notes", analysis.language_rationale)
    console.print(table)

    if analysis.sample_snippet:
        snippet = analysis.sample_snippet
        if len(snippet) > 320:
            snippet = snippet[:320] + "…"
        console.print(Panel(snippet, title="Sample Text Preview", border_style="dim"))

    if analysis.warnings:
        for w in analysis.warnings:
            console.print(f"[yellow]⚠ {w}[/yellow]")


@app.command()
def analyze(
    pdf_path: Path = typer.Argument(
        ..., exists=True, readable=True, help="Path to a PDF file or a folder of page images."
    ),
    samples: int = typer.Option(5, "--samples", "-s", min=1, max=15, help="Pages to sample."),
    no_ocr_probe: bool = typer.Option(
        False, "--no-ocr-probe", help="Skip quick OCR probe on scanned PDFs."
    ),
) -> None:
    """Analyze a PDF to detect direct vs scanned pages and probable language(s)."""
    with console.status("[cyan]Inspecting PDF pages and detecting language...[/cyan]"):
        result = analyze_pdf(
            pdf_path,
            max_samples=samples,
            probe_ocr_if_scanned=not no_ocr_probe,
        )
    _render_analysis(result)

    # Show per-sample breakdown
    sample_table = Table(title="Sampled Page Details", border_style="dim")
    sample_table.add_column("Page", justify="right")
    sample_table.add_column("Chars", justify="right")
    sample_table.add_column("Image %", justify="right")
    sample_table.add_column("Direct?", justify="center")
    sample_table.add_column("Reason")
    for p in result.page_samples:
        direct_label = "[green]Yes[/green]" if p.has_direct_text else "[yellow]No (OCR)[/yellow]"
        sample_table.add_row(
            str(p.page_number),
            str(p.char_count),
            f"{p.image_coverage * 100:.0f}%",
            direct_label,
            p.reason,
        )
    console.print(sample_table)


@app.command()
def extract(
    pdf_path: Path = typer.Argument(
        ..., exists=True, readable=True, help="Path to a PDF file or a folder of page images."
    ),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output .txt draft path."),
    lang: Optional[str] = typer.Option(
        None,
        "--lang",
        "-l",
        help="Language code(s), e.g. eng, hin, san, san_iast, or san+eng.",
    ),
    pages: Optional[str] = typer.Option(
        None,
        "--pages",
        "-p",
        help="Single page (e.g. -p 4) or page range (e.g. -p 4-8).",
    ),
    start_page: Optional[int] = typer.Option(None, "--start", min=1, help="First page (1-indexed)."),
    end_page: Optional[int] = typer.Option(None, "--end", min=1, help="Last page (1-indexed)."),
    mode: Optional[ExtractionMode] = typer.Option(
        None, "--mode", "-m", case_sensitive=False, help="auto, direct, or ocr."
    ),
    backend: OCRBackendType = typer.Option(
        OCRBackendType.AUTO, "--backend", "-b", case_sensitive=False, help="OCR engine: auto, tesseract, easyocr."
    ),
    dpi: int = typer.Option(300, "--dpi", min=120, max=600, help="Render DPI for OCR pages."),
    append: bool = typer.Option(False, "--append", help="Append to output file instead of overwriting."),
    no_markers: bool = typer.Option(False, "--no-markers", help="Omit page boundary markers."),
    header: Optional[bool] = typer.Option(
        None,
        "--header/--no-header",
        help="Include metadata header and running page headers/footers/page numbers. Use --no-header to strip them.",
    ),
    highlight_bold: bool = typer.Option(
        True,
        "--highlight-bold/--no-highlight-bold",
        help="Add blank lines before and after bold text / mantra paragraphs.",
    ),
    no_preprocess: bool = typer.Option(False, "--no-preprocess", help="Disable image preprocessing for OCR."),
    interactive: str = typer.Option(
        "y",
        "--interactive",
        "-i",
        help="Prompt for confirmation (y/n). Use '-i n' to run with defaults and no prompts.",
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip interactive confirmation prompts (same as -i n)."),
) -> None:
    """Analyze a PDF, confirm language & page range, and extract a draft .txt file."""
    with console.status("[cyan]Analyzing PDF (sampling pages & detecting language)...[/cyan]"):
        analysis = analyze_pdf(
            pdf_path,
            probe_ocr_if_scanned=(mode != ExtractionMode.DIRECT),
            backend_preference=backend,
        )

    if analysis.total_pages == 0:
        console.print("[red]Error: PDF has no pages.[/red]")
        raise typer.Exit(code=1)

    _render_analysis(analysis)

    try:
        prompt_user = (not yes) and _parse_interactive_flag(interactive)
    except ValueError as exc:
        console.print(f"[red]Error: {exc}[/red]")
        raise typer.Exit(code=1)

    if pages is not None and (start_page is not None or end_page is not None):
        console.print("[red]Error: Use either -p/--pages OR --start/--end, not both.[/red]")
        raise typer.Exit(code=1)

    # Resolve defaults from analysis / CLI options
    selected_langs = (
        normalize_languages([lang]) if lang else list(analysis.detected_languages)
    )
    selected_mode = mode if mode is not None else analysis.recommended_mode

    if pages is not None:
        try:
            sel_start, sel_end = parse_page_range(pages, analysis.total_pages)
        except ValueError as exc:
            console.print(f"[red]Error: {exc}[/red]")
            raise typer.Exit(code=1)
    else:
        sel_start = start_page if start_page is not None else 1
        sel_end = end_page if end_page is not None else analysis.total_pages
        sel_end = min(sel_end, analysis.total_pages)

    if prompt_user:
        console.print("\n[bold]Confirm Extraction Settings[/bold]")
        console.print(
            "[dim]Available language codes: "
            + ", ".join(f"[bold]{code}[/bold] ({p.label})" for code, p in LANGUAGE_PROFILES.items())
            + ". Combine with '+', e.g. san+eng.[/dim]"
        )
        while True:
            lang_input = Prompt.ask(
                "Language(s)",
                default="+".join(selected_langs),
            )
            try:
                selected_langs = normalize_languages([lang_input])
                break
            except ValueError as exc:
                console.print(f"[red]{exc}[/red]")

        console.print(f"[dim]PDF has {analysis.total_pages} page(s). Choose a range to process.[/dim]")
        while True:
            sel_start = IntPrompt.ask("Start page", default=sel_start)
            if 1 <= sel_start <= analysis.total_pages:
                break
            console.print(f"[red]Start page must be between 1 and {analysis.total_pages}.[/red]")

        default_end = max(sel_start, sel_end)
        while True:
            sel_end = IntPrompt.ask("End page", default=default_end)
            if sel_start <= sel_end <= analysis.total_pages:
                break
            console.print(f"[red]End page must be between {sel_start} and {analysis.total_pages}.[/red]")

        mode_str = Prompt.ask(
            "Extraction mode",
            choices=["auto", "direct", "ocr"],
            default=selected_mode.value,
        )
        selected_mode = ExtractionMode(mode_str)

        default_out = output or suggest_default_output_path(
            pdf_path, sel_start, sel_end, analysis.total_pages
        )
        out_str = Prompt.ask("Output .txt path", default=str(default_out))
        output_path = Path(out_str)

        if header is None:
            include_header = Confirm.ask(
                "header (include metadata header, page headers/footers & page numbers)?",
                default=False,
            )
        else:
            include_header = header

        if output_path.exists() and not append:
            overwrite = Confirm.ask(
                f"'{output_path.name}' already exists. Overwrite it?",
                default=True,
            )
            append = not overwrite

        if not Confirm.ask(
            f"Proceed with pages [bold]{sel_start}-{sel_end}[/bold] "
            f"({sel_end - sel_start + 1} pages), lang=[bold]{'+'.join(selected_langs)}[/bold], "
            f"mode=[bold]{selected_mode.value}[/bold], header=[bold]{'y' if include_header else 'n'}[/bold]?",
            default=True,
        ):
            console.print("[yellow]Aborted by user.[/yellow]")
            raise typer.Exit(code=0)
    else:
        include_header = False if header is None else header
        output_path = output or suggest_default_output_path(
            pdf_path, sel_start, sel_end, analysis.total_pages
        )

    # Check OCR availability & missing language models before starting
    ocr_status = get_system_ocr_status()
    if selected_mode == ExtractionMode.OCR and not ocr_status["any_ocr_available"]:
        console.print(
            "[red]Cannot run OCR mode: no OCR engine is installed.[/red]\n"
            "Install Tesseract OCR (Windows: [bold]winget install UB-Mannheim.TesseractOCR[/bold]) "
            "and run [bold]bookmaker setup-tessdata[/bold], or install optional EasyOCR."
        )
        raise typer.Exit(code=1)

    if selected_mode != ExtractionMode.DIRECT and ocr_status["recommended_backend"] == "tesseract":
        tess_installed = set(ocr_status["backends"]["tesseract"]["installed_languages"])
        missing_models = []
        for lcode in selected_langs:
            profile = LANGUAGE_PROFILES.get(lcode)
            if profile and not any(tc in tess_installed for tc in profile.tesseract_codes):
                missing_models.append(f"{profile.label} ({profile.tesseract_codes[0]}.traineddata)")
        if missing_models:
            console.print(
                "[yellow]⚠ Missing Tesseract language model(s):[/yellow] "
                + ", ".join(missing_models)
                + "\n  Run [bold].venv\\Scripts\\bookmaker.exe setup-tessdata[/bold] to download "
                "eng, hin, san, and lat models into [bold].\\tessdata[/bold]."
            )
            if prompt_user and selected_mode == ExtractionMode.OCR:
                if not Confirm.ask("Continue anyway?", default=False):
                    raise typer.Exit(code=1)

    options = ExtractionOptions(
        pdf_path=str(pdf_path),
        output_path=str(output_path),
        languages=selected_langs,
        start_page=sel_start,
        end_page=sel_end,
        mode=selected_mode,
        backend=backend,
        dpi=dpi,
        include_page_markers=not no_markers,
        include_header=include_header,
        strip_headers_footers=not include_header,
        highlight_bold=highlight_bold,
        append=append,
        preprocess_images=not no_preprocess,
    )

    cancel_event = threading.Event()
    prev_sigint = signal.getsignal(signal.SIGINT)

    def _handle_sigint(sig, frame):
        if not cancel_event.is_set():
            cancel_event.set()
            console.print("\n[yellow]Cancelling after current page — saving partial draft...[/yellow]")
        else:
            # Second Ctrl+C forces exit
            sys.exit(130)

    signal.signal(signal.SIGINT, _handle_sigint)

    console.print()
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(bar_width=32),
        MofNCompleteColumn(),
        TextColumn("[progress.percentage]{task.percentage:>5.1f}%"),
        TimeElapsedColumn(),
        TextColumn("ETA"),
        TimeRemainingColumn(),
        TextColumn("{task.fields[details]}"),
        console=console,
    ) as progress:
        task_id = progress.add_task(
            f"Extracting p.{sel_start}-{sel_end}",
            total=sel_end - sel_start + 1,
            details="[dim]starting...[/dim]",
        )

        def on_progress(event: ProgressEvent) -> None:
            parts = [event.message, f"{event.total_words:,} words"]
            if event.direct_pages:
                parts.append(f"dir:{event.direct_pages}")
            if event.ocr_pages:
                parts.append(f"ocr:{event.ocr_pages}")
            if event.avg_ocr_confidence is not None:
                parts.append(f"conf:{event.avg_ocr_confidence:.0f}%")
            if event.error_pages:
                parts.append(f"[red]err:{event.error_pages}[/red]")
            progress.update(
                task_id,
                completed=event.completed_pages,
                details="[dim]" + " | ".join(parts) + "[/dim]",
            )

        try:
            summary = extract_pdf_to_text(
                options,
                progress_callback=on_progress,
                cancel_event=cancel_event,
            )
        finally:
            signal.signal(signal.SIGINT, prev_sigint)

    console.print()
    title = "Extraction Cancelled (Partial Draft Saved)" if summary.cancelled else "Extraction Complete"
    border = "yellow" if summary.cancelled else "green"
    res_table = Table(title=title, show_header=False, border_style=border)
    res_table.add_column("Metric", style="bold")
    res_table.add_column("Value")
    res_table.add_row("Output File", summary.output_path)
    res_table.add_row("Pages Processed", f"{summary.completed_pages} / {summary.total_pages_in_range}")
    res_table.add_row("Direct / OCR / Empty / Errors", f"{summary.direct_pages} / {summary.ocr_pages} / {summary.empty_pages} / {summary.error_pages}")
    res_table.add_row("Words / Characters", f"{summary.total_words:,} / {summary.total_chars:,}")
    if summary.avg_ocr_confidence is not None:
        res_table.add_row("Avg OCR Confidence", f"{summary.avg_ocr_confidence:.1f}%")
    if summary.backend_used:
        res_table.add_row("OCR Engine Used", summary.backend_used)
    res_table.add_row("Elapsed Time", f"{summary.elapsed_seconds:.2f}s")
    console.print(res_table)

    if summary.warnings:
        for w in summary.warnings[:8]:
            console.print(f"[yellow]⚠ {w}[/yellow]")
        if len(summary.warnings) > 8:
            console.print(f"[dim]...and {len(summary.warnings) - 8} more warning(s).[/dim]")


@app.command()
def doctor() -> None:
    """Check OCR engines, Tesseract binary, and installed language models."""
    status = get_system_ocr_status()
    console.print(f"[bold]b_bookmaker v{__version__} — Environment Diagnostics[/bold]\n")

    table = Table(border_style="cyan")
    table.add_column("Engine", style="bold")
    table.add_column("Status")
    table.add_column("Installed Languages")
    table.add_column("Notes / Setup")

    tess = status["backends"]["tesseract"]
    tess_state = "[green]Ready[/green]" if tess["available"] else "[yellow]Missing[/yellow]"
    tess_notes = (
        f"cmd={tess['command_path']} | tessdata={tess['tessdata_dir']}"
        if tess["available"]
        else (tess["setup_hint"] or "")
    )
    table.add_row(
        "tesseract",
        tess_state,
        ", ".join(tess["installed_languages"]) or "[dim]none[/dim]",
        tess_notes,
    )

    easy = status["backends"]["easyocr"]
    easy_state = "[green]Ready[/green]" if easy["available"] else "[dim]Not installed (optional)[/dim]"
    table.add_row(
        "easyocr",
        easy_state,
        ", ".join(easy["installed_languages"]) or "[dim]—[/dim]",
        rich_escape(easy["setup_hint"]) if easy["setup_hint"] else "Optional pure-Python fallback ready.",
    )
    console.print(table)

    if not status["any_ocr_available"]:
        console.print(
            "\n[yellow]Note:[/yellow] Direct-text PDFs work right now without any OCR engine.\n"
            "For scanned PDFs, install Tesseract:\n"
            "  • Windows: [bold]winget install UB-Mannheim.TesseractOCR[/bold]\n"
            "  • Then download Hindi/Sanskrit/IAST models: [bold]bookmaker setup-tessdata[/bold]"
        )


@app.command("setup-tessdata")
def setup_tessdata(
    langs: str = typer.Option(
        "eng,hin,san,lat",
        "--langs",
        help="Comma-separated Tesseract traineddata codes to download.",
    ),
    dest: Optional[Path] = typer.Option(
        None, "--dir", help="Target directory (defaults to ./tessdata)."
    ),
) -> None:
    """Download high-accuracy tessdata_best files (eng, hin, san, lat) for Tesseract."""
    target = dest or (Path.cwd() / "tessdata")
    requested = [x.strip() for x in langs.split(",") if x.strip()]
    console.print(f"[cyan]Downloading tessdata_best models ({', '.join(requested)}) into {target}...[/cyan]")

    try:
        paths = download_tessdata_best(
            langs=requested,
            target_dir=target,
            progress_callback=lambda code, msg: console.print(f"  • {msg}"),
        )
    except Exception as exc:
        console.print(f"[red]Download failed:[/red] {exc}")
        raise typer.Exit(code=1)

    console.print(f"[green]Downloaded {len(paths)} model(s) successfully.[/green]")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host."),
    port: int = typer.Option(8000, "--port", "-p", help="Bind port."),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload for dev."),
) -> None:
    """Launch the local web app interface."""
    import uvicorn

    console.print(
        Panel(
            f"Open your browser at [bold cyan]http://{host}:{port}[/bold cyan]\n"
            "[dim]Press Ctrl+C to stop the server.[/dim]",
            title=f"b_bookmaker Web App v{__version__}",
            border_style="cyan",
        )
    )
    uvicorn.run("bookmaker.web.app:app", host=host, port=port, reload=reload)


@app.command("to-epub")
def to_epub(
    txt_path: Path = typer.Argument(
        ..., exists=True, readable=True, help="Path to a .txt file or a folder of .txt files to merge."
    ),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output .epub path."),
    map_log: Optional[Path] = typer.Option(None, "--map-log", help="Output page-mapping log path (.txt)."),
    title: Optional[str] = typer.Option(None, "--title", "-t", help="Book title."),
    author: str = typer.Option("Unknown", "--author", "-a", help="Book author."),
    lang: Optional[str] = typer.Option(None, "--lang", "-l", help="Language (auto-detected if omitted)."),
    max_chars: int = typer.Option(2200, "--max-chars", min=300, max=6000, help="Max characters per mobile EPUB page."),
    max_lines: int = typer.Option(42, "--max-lines", min=10, max=100, help="Max visual mobile lines per EPUB page."),
    flow: bool = typer.Option(
        True,
        "--flow/--no-flow",
        help="Flow consecutive source pages to fill each EPUB page tightly (use --no-flow to force breaks between source pages).",
    ),
    no_page_numbers: bool = typer.Option(False, "--no-page-numbers", help="Hide EPUB page number footer."),
    no_mantras: bool = typer.Option(False, "--no-mantras", help="Disable special styling for isolated mantra blocks."),
) -> None:
    """Convert a .txt file (or merge all .txt files in a folder) into a mobile-friendly EPUB 3."""
    if txt_path.is_dir():
        txt_files = list_text_files(txt_path)
        if not txt_files:
            console.print(f"[red]No .txt files found in folder: {txt_path}[/red]")
            raise typer.Exit(code=1)
        default_title = txt_path.name.replace("_", " ").strip()
        default_out = output or txt_path.with_name(f"{txt_path.name}.epub")
        console.print(
            f"[cyan]Merging {len(txt_files)} .txt file(s) from folder:[/cyan] "
            + ", ".join(p.name for p in txt_files[:8])
            + (f" (+{len(txt_files) - 8} more)" if len(txt_files) > 8 else "")
        )
    else:
        txt_files = [txt_path]
        default_title = txt_path.stem.replace("_", " ").strip()
        default_out = output or txt_path.with_suffix(".epub")

    options = EpubBuildOptions(
        txt_path=str(txt_files[0]),
        output_path=str(default_out),
        map_log_path=str(map_log) if map_log else None,
        title=(title or "").strip() or default_title,
        author=author,
        language=lang,
        max_chars_per_page=max_chars,
        max_lines_per_page=max_lines,
        flow_pages=flow,
        include_page_number_footer=not no_page_numbers,
        highlight_mantras=not no_mantras,
    )

    try:
        with console.status("[cyan]Paginating text and building mobile EPUB...[/cyan]"):
            result = build_epub_from_text_files(txt_files, options)
    except Exception as exc:
        console.print(f"[red]EPUB conversion failed:[/red] {exc}")
        raise typer.Exit(code=1)

    summary_table = Table(title="Mobile EPUB Created", show_header=False, border_style="green")
    summary_table.add_column("Field", style="bold green")
    summary_table.add_column("Value")
    summary_table.add_row("Title", result.title)
    summary_table.add_row("Author", result.author)
    summary_table.add_row("Language", result.language)
    if len(txt_files) > 1:
        summary_table.add_row("Merged TXT Files", f"{len(txt_files)} file(s)")
    summary_table.add_row("EPUB File", result.epub_path)
    summary_table.add_row("Page Map Log", result.map_log_path)
    summary_table.add_row("Source → EPUB Pages", f"{result.source_page_count} → {result.epub_page_count}")
    summary_table.add_row("Split Source Pages", str(result.split_source_pages))
    console.print(summary_table)

    # Preview mapping table
    map_table = Table(title="Page Mapping Preview", border_style="cyan")
    map_table.add_column("Source Page", justify="right")
    map_table.add_column("EPUB Pages", style="bold cyan")
    map_table.add_column("Chars", justify="right")
    map_table.add_column("Status")
    preview = result.mappings[:25]
    for m in preview:
        status_style = f"[yellow]{m.status}[/yellow]" if m.epub_end > m.epub_start else m.status
        map_table.add_row(f"Page {m.source_page}", m.epub_label, str(m.source_chars), status_style)
    console.print(map_table)
    if len(result.mappings) > len(preview):
        console.print(
            f"[dim]...showing first {len(preview)} of {len(result.mappings)} mappings. "
            f"Full log saved to {result.map_log_path}[/dim]"
        )
    for w in result.warnings:
        console.print(f"[yellow]⚠ {w}[/yellow]")


@app.command("e2c")
def e2c(
    pdf_path: Path = typer.Argument(
        ..., exists=True, readable=True, help="Path to a PDF file or a folder of page images."
    ),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output .epub path."),
    map_log: Optional[Path] = typer.Option(None, "--map-log", help="Output page-mapping log path (.txt)."),
    txt_dir: Optional[Path] = typer.Option(
        None, "--txt-dir", help="Directory for intermediate draft .txt file(s) (defaults beside PDF)."
    ),
    lang: Optional[str] = typer.Option(
        None, "--lang", "-l", help="Language code(s), e.g. eng, hin, san, san_iast, or san+eng."
    ),
    pages: Optional[str] = typer.Option(
        None, "--pages", "-p", help="Single page (e.g. -p 4) or page range (e.g. -p 4-10)."
    ),
    start_page: Optional[int] = typer.Option(None, "--start", min=1, help="First page (1-indexed)."),
    end_page: Optional[int] = typer.Option(None, "--end", min=1, help="Last page (1-indexed)."),
    mode: Optional[ExtractionMode] = typer.Option(
        None, "--mode", "-m", case_sensitive=False, help="auto, direct, or ocr."
    ),
    backend: OCRBackendType = typer.Option(
        OCRBackendType.AUTO, "--backend", "-b", case_sensitive=False, help="OCR engine: auto, tesseract, easyocr."
    ),
    dpi: int = typer.Option(300, "--dpi", min=120, max=600, help="Render DPI for OCR pages."),
    header: Optional[bool] = typer.Option(
        None,
        "--header/--no-header",
        help="Include metadata header and running page headers/footers/page numbers (default: n).",
    ),
    highlight_bold: bool = typer.Option(
        True, "--highlight-bold/--no-highlight-bold", help="Add blank lines around bold text / mantras."
    ),
    no_preprocess: bool = typer.Option(False, "--no-preprocess", help="Disable image preprocessing for OCR."),
    chunk_pages: int = typer.Option(
        0,
        "--chunk-pages",
        min=0,
        help="Optional max PDF pages per intermediate .txt chunk file (0 = auto by char limit).",
    ),
    max_txt_chars: int = typer.Option(
        40000,
        "--max-txt-chars",
        min=500,
        help="Roll over to a new .txt file when an extracted chunk reaches this many characters.",
    ),
    title: Optional[str] = typer.Option(None, "--title", "-t", help="EPUB book title."),
    author: str = typer.Option("Unknown", "--author", "-a", help="EPUB book author."),
    max_chars: int = typer.Option(2200, "--max-chars", min=300, max=6000, help="Max characters per EPUB page."),
    max_lines: int = typer.Option(42, "--max-lines", min=10, max=100, help="Max visual lines per EPUB page."),
    flow: bool = typer.Option(
        True,
        "--flow/--no-flow",
        help="Flow consecutive source pages to fill each EPUB page tightly.",
    ),
    no_page_numbers: bool = typer.Option(False, "--no-page-numbers", help="Hide EPUB page number footer."),
    no_mantras: bool = typer.Option(False, "--no-mantras", help="Disable special styling for mantra blocks."),
    interactive: str = typer.Option(
        "y", "--interactive", "-i", help="Prompt for confirmation (y/n). Use '-i n' for defaults with no prompts."
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip interactive confirmation prompts (same as -i n)."),
) -> None:
    """Pipeline: Extract PDF to one or more .txt files (tracked as an array), then build a mobile EPUB 3."""
    with console.status("[cyan]Analyzing PDF (sampling pages & detecting language)...[/cyan]"):
        analysis = analyze_pdf(
            pdf_path,
            probe_ocr_if_scanned=(mode != ExtractionMode.DIRECT),
            backend_preference=backend,
        )

    if analysis.total_pages == 0:
        console.print("[red]Error: PDF has no pages.[/red]")
        raise typer.Exit(code=1)

    _render_analysis(analysis)

    try:
        prompt_user = (not yes) and _parse_interactive_flag(interactive)
    except ValueError as exc:
        console.print(f"[red]Error: {exc}[/red]")
        raise typer.Exit(code=1)

    if pages is not None and (start_page is not None or end_page is not None):
        console.print("[red]Error: Use either -p/--pages OR --start/--end, not both.[/red]")
        raise typer.Exit(code=1)

    selected_langs = normalize_languages([lang]) if lang else list(analysis.detected_languages)
    selected_mode = mode if mode is not None else analysis.recommended_mode

    if pages is not None:
        try:
            sel_start, sel_end = parse_page_range(pages, analysis.total_pages)
        except ValueError as exc:
            console.print(f"[red]Error: {exc}[/red]")
            raise typer.Exit(code=1)
    else:
        sel_start = start_page if start_page is not None else 1
        sel_end = end_page if end_page is not None else analysis.total_pages
        sel_end = min(sel_end, analysis.total_pages)

    src_base = pdf_path.name if pdf_path.is_dir() else pdf_path.stem
    if prompt_user:
        console.print("\n[bold]Confirm e2c Pipeline Settings (Source → TXT[] → EPUB)[/bold]")
        while True:
            lang_input = Prompt.ask("Language(s)", default="+".join(selected_langs))
            try:
                selected_langs = normalize_languages([lang_input])
                break
            except ValueError as exc:
                console.print(f"[red]{exc}[/red]")

        while True:
            sel_start = IntPrompt.ask("Start page", default=sel_start)
            if 1 <= sel_start <= analysis.total_pages:
                break
            console.print(f"[red]Start page must be between 1 and {analysis.total_pages}.[/red]")

        while True:
            sel_end = IntPrompt.ask("End page", default=max(sel_start, sel_end))
            if sel_start <= sel_end <= analysis.total_pages:
                break
            console.print(f"[red]End page must be between {sel_start} and {analysis.total_pages}.[/red]")

        mode_str = Prompt.ask("Extraction mode", choices=["auto", "direct", "ocr"], default=selected_mode.value)
        selected_mode = ExtractionMode(mode_str)
        include_header = (
            Confirm.ask("header (include metadata header, page headers/footers & page numbers)?", default=False)
            if header is None
            else header
        )
        default_epub = output or (
            pdf_path.with_name(f"{src_base}.epub")
            if sel_start == 1 and sel_end == analysis.total_pages
            else pdf_path.with_name(f"{src_base}_p{sel_start}-{sel_end}.epub")
        )
        epub_output_path = Path(Prompt.ask("Output .epub path", default=str(default_epub)))
        if not Confirm.ask(
            f"Run e2c for pages [bold]{sel_start}-{sel_end}[/bold], lang=[bold]{'+'.join(selected_langs)}[/bold], "
            f"mode=[bold]{selected_mode.value}[/bold], header=[bold]{'y' if include_header else 'n'}[/bold]?",
            default=True,
        ):
            console.print("[yellow]Aborted by user.[/yellow]")
            raise typer.Exit(code=0)
    else:
        include_header = False if header is None else header
        epub_output_path = output or (
            pdf_path.with_name(f"{src_base}.epub")
            if sel_start == 1 and sel_end == analysis.total_pages
            else pdf_path.with_name(f"{src_base}_p{sel_start}-{sel_end}.epub")
        )

    ocr_status = get_system_ocr_status()
    if selected_mode == ExtractionMode.OCR and not ocr_status["any_ocr_available"]:
        console.print("[red]Cannot run OCR mode: no OCR engine is installed.[/red]")
        raise typer.Exit(code=1)

    # Step 1: Extract PDF into an array of draft .txt files (auto-rolling over when chunk exceeds size limit)
    target_txt_dir = (txt_dir or pdf_path.parent).expanduser().resolve()
    target_txt_dir.mkdir(parents=True, exist_ok=True)
    txt_files: list[Path] = []
    total_pages_in_range = sel_end - sel_start + 1
    total_words = 0
    total_chars = 0
    direct_total = 0
    ocr_total = 0
    error_total = 0

    cancel_event = threading.Event()
    prev_sigint = signal.getsignal(signal.SIGINT)

    def _handle_sigint(sig, frame):
        if not cancel_event.is_set():
            cancel_event.set()
            console.print("\n[yellow]Cancelling after current page...[/yellow]")
        else:
            sys.exit(130)

    signal.signal(signal.SIGINT, _handle_sigint)

    console.print(f"\n[bold cyan]Step 1/2:[/bold cyan] Extracting pages {sel_start}-{sel_end} into draft TXT array...")
    chunk_start = sel_start
    chunk_index = 1
    completed_overall = 0

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(bar_width=32),
            MofNCompleteColumn(),
            TextColumn("[progress.percentage]{task.percentage:>5.1f}%"),
            TimeElapsedColumn(),
            TextColumn("ETA"),
            TimeRemainingColumn(),
            TextColumn("{task.fields[details]}"),
            console=console,
        ) as progress:
            task_id = progress.add_task(
                f"e2c p.{sel_start}-{sel_end}",
                total=total_pages_in_range,
                details="[dim]starting...[/dim]",
            )

            while chunk_start <= sel_end and not cancel_event.is_set():
                # First compute tentative chunk end
                if chunk_pages > 0:
                    tentative_end = min(sel_end, chunk_start + chunk_pages - 1)
                else:
                    tentative_end = sel_end

                # Build unique chunk file path
                if chunk_index == 1 and tentative_end == sel_end and chunk_pages == 0:
                    chunk_path = target_txt_dir / f"{src_base}_p{chunk_start}-{tentative_end}_draft.txt"
                else:
                    chunk_path = target_txt_dir / f"{src_base}_part{chunk_index:02d}_p{chunk_start}-{tentative_end}_draft.txt"

                # Extract one page at a time or chunk range so dynamic max_txt_chars rollover is exact
                chunk_chars = 0
                actual_end = chunk_start
                page_cursor = chunk_start
                first_in_chunk = True

                while page_cursor <= tentative_end and not cancel_event.is_set():
                    opts = ExtractionOptions(
                        pdf_path=str(pdf_path),
                        output_path=str(chunk_path),
                        languages=selected_langs,
                        start_page=page_cursor,
                        end_page=page_cursor,
                        mode=selected_mode,
                        backend=backend,
                        dpi=dpi,
                        include_page_markers=True,
                        include_header=(include_header and first_in_chunk),
                        strip_headers_footers=not include_header,
                        highlight_bold=highlight_bold,
                        append=(not first_in_chunk),
                        preprocess_images=not no_preprocess,
                    )
                    summary = extract_pdf_to_text(opts, cancel_event=cancel_event)
                    first_in_chunk = False
                    actual_end = page_cursor
                    chunk_chars += summary.total_chars
                    total_chars += summary.total_chars
                    total_words += summary.total_words
                    direct_total += summary.direct_pages
                    ocr_total += summary.ocr_pages
                    error_total += summary.error_pages
                    completed_overall += summary.completed_pages

                    progress.update(
                        task_id,
                        completed=completed_overall,
                        details=(
                            f"[dim]p.{page_cursor} | {total_words:,} words | "
                            f"txt_chunks:{len(txt_files) + 1}[/dim]"
                        ),
                    )
                    page_cursor += 1
                    # Roll over to a new .txt file once chunk hits max_txt_chars
                    if page_cursor <= tentative_end and chunk_chars >= max_txt_chars:
                        break

                # Rename chunk filename cleanly if it rolled over early
                if actual_end != tentative_end or chunk_index > 1:
                    final_chunk_path = (
                        target_txt_dir
                        / f"{src_base}_part{chunk_index:02d}_p{chunk_start}-{actual_end}_draft.txt"
                    )
                    if chunk_path != final_chunk_path and chunk_path.exists():
                        if final_chunk_path.exists():
                            final_chunk_path.unlink()
                        chunk_path.rename(final_chunk_path)
                        chunk_path = final_chunk_path

                if chunk_path.exists():
                    txt_files.append(chunk_path)

                chunk_start = actual_end + 1
                chunk_index += 1
    finally:
        signal.signal(signal.SIGINT, prev_sigint)

    if not txt_files:
        console.print("[red]No text files were generated; aborting EPUB conversion.[/red]")
        raise typer.Exit(code=1)

    if cancel_event.is_set():
        console.print(
            f"[yellow]Extraction cancelled — {len(txt_files)} partial .txt file(s) saved.[/yellow]"
        )
        raise typer.Exit(code=130)

    # Step 2: Convert remembered TXT array directly into one mobile EPUB 3 + mapping log
    console.print(
        f"\n[bold cyan]Step 2/2:[/bold cyan] Converting {len(txt_files)} tracked .txt file(s) to mobile EPUB..."
    )
    epub_opts = EpubBuildOptions(
        txt_path=str(txt_files[0]),
        output_path=str(epub_output_path),
        map_log_path=str(map_log) if map_log else None,
        title=(title or "").strip() or src_base.replace("_", " ").strip(),
        author=author,
        language=selected_langs[0] if selected_langs else None,
        max_chars_per_page=max_chars,
        max_lines_per_page=max_lines,
        flow_pages=flow,
        include_page_number_footer=not no_page_numbers,
        highlight_mantras=not no_mantras,
    )
    result = build_epub_from_text_files(txt_files, epub_opts)

    summary_table = Table(title="e2c Pipeline Complete", show_header=False, border_style="green")
    summary_table.add_column("Field", style="bold green")
    summary_table.add_column("Value")
    summary_table.add_row("Source PDF", f"{pdf_path} (p.{sel_start}-{sel_end})")
    summary_table.add_row("TXT Files Array", f"{len(txt_files)} file(s): " + ", ".join(p.name for p in txt_files))
    summary_table.add_row("Direct / OCR / Errors", f"{direct_total} / {ocr_total} / {error_total}")
    summary_table.add_row("Total Words / Chars", f"{total_words:,} / {total_chars:,}")
    summary_table.add_row("EPUB File", result.epub_path)
    summary_table.add_row("Page Map Log", result.map_log_path)
    summary_table.add_row("Source → EPUB Pages", f"{result.source_page_count} → {result.epub_page_count}")
    console.print(summary_table)

    map_table = Table(title="Page Mapping Preview", border_style="cyan")
    map_table.add_column("Source Page", justify="right")
    map_table.add_column("EPUB Pages", style="bold cyan")
    map_table.add_column("Chars", justify="right")
    map_table.add_column("Status")
    preview = result.mappings[:25]
    for m in preview:
        status_style = f"[yellow]{m.status}[/yellow]" if m.epub_end > m.epub_start else m.status
        map_table.add_row(f"Page {m.source_page}", m.epub_label, str(m.source_chars), status_style)
    console.print(map_table)
    if len(result.mappings) > len(preview):
        console.print(
            f"[dim]...showing first {len(preview)} of {len(result.mappings)} mappings. "
            f"Full log saved to {result.map_log_path}[/dim]"
        )


@app.command()
def version() -> None:
    """Show version information."""
    console.print(f"b_bookmaker {__version__}")


if __name__ == "__main__":
    app()
