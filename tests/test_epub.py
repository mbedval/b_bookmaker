"""Automated tests for mobile EPUB generation and page-mapping trace logs."""

from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from bookmaker.cli import app as cli_app
from bookmaker.epub_builder import (
    EpubBuildOptions,
    build_epub_from_text,
    parse_blocks_with_mantras,
    parse_source_text_pages,
)
from bookmaker.web.app import create_app


def test_parse_source_pages_and_mantras():
    sample = (
        "############################################################\n"
        "# b_bookmaker — Draft Text Extraction\n"
        "############################################################\n\n"
        "=== Page 1 ===\n"
        "यह सामान्य परिचय है।\n\n\n"
        "ॐ नमः शिवाय। ह्रीं श्रीं क्लीं।\n\n\n"
        "इसके बाद विस्तृत व्याख्या दी गई है।\n\n"
        "=== Page 2 [OCR: san | conf 90%] ===\n"
        "द्वितीय पृष्ठ का पाठ।\n"
    )
    pages = parse_source_text_pages(sample)
    assert [p.page_number for p in pages] == [1, 2]

    blocks = parse_blocks_with_mantras(pages[0].text, highlight_mantras=True)
    assert len(blocks) == 3
    assert blocks[0].is_mantra is False
    assert blocks[1].is_mantra is True
    assert "ॐ नमः शिवाय" in blocks[1].text
    assert blocks[2].is_mantra is False

    # Normal Hindi prose sandwiched between two bold mantras must NOT become a mantra
    sandwiched = (
        "तत्रैव सम्प्रलीयन्ते शान्तरूपाः निरञ्जनाः ।\nसह साधक चित्तेन तेनैते शिवधर्मीः ।।\n\n\n"
        "प्रारम्भिक साधना काल से सिद्धावस्था पर्यन्त मान्त्रिक क्रिया का ही प्राधान्य है। "
        "इसे मंत्रयोग कहा जाता है।\n\n\n"
        "दे ब्रह्मणी वेदितव्ये शब्द ब्रह्म परञ्च तत् ।\nशाब्दे ब्रह्मणि निष्णातः परं ब्रह्माणि गच्छति ।।"
    )
    sb = parse_blocks_with_mantras(sandwiched, highlight_mantras=True)
    assert len(sb) == 3
    assert sb[0].is_mantra is True
    assert sb[1].is_mantra is False
    assert sb[2].is_mantra is True


def test_epub_pagination_overflow_and_page_map_log(tmp_path: Path):
    long_p1 = " ".join(
        [f"यह वाक्य क्रमांक {i} है जो मोबाइल स्क्रीन पर विभाजन की जाँच करने के लिए लिखा गया है।" for i in range(1, 22)]
    )
    txt_file = tmp_path / "mantra_book.txt"
    txt_file.write_text(
        f"=== Page 1 ===\n{long_p1}\n\n"
        f"=== Page 2 ===\nद्वितीय पृष्ठ संक्षिप्त है।\n\n\n"
        f"ॐ भूर्भुवः स्वः।\n\n\n"
        f"अंतिम पंक्ति।\n",
        encoding="utf-8",
    )

    out_epub = tmp_path / "mantra_mobile.epub"
    res = build_epub_from_text(
        EpubBuildOptions(
            txt_path=str(txt_file),
            output_path=str(out_epub),
            title="Mantra Test Book",
            author="Tester",
            max_chars_per_page=550,
            max_lines_per_page=18,
            flow_pages=False,
        )
    )

    assert out_epub.exists()
    map_path = Path(res.map_log_path)
    assert map_path.exists()

    # Page 1 must split across multiple EPUB pages, pushing Page 2 forward!
    assert res.source_page_count == 2
    assert res.epub_page_count >= 3
    assert res.split_source_pages >= 1
    m1, m2 = res.mappings[0], res.mappings[1]
    assert m1.source_page == 1
    assert m1.epub_start == 1
    assert m1.epub_end >= 2
    assert m1.epub_label == f"epub.p1-{m1.epub_end}"
    assert m2.source_page == 2
    assert m2.epub_start == m1.epub_end + 1

    log_content = map_path.read_text(encoding="utf-8")
    assert m1.epub_label in log_content
    assert m2.epub_label in log_content

    # Validate EPUB 3 archive specification & well-formed XML
    with zipfile.ZipFile(out_epub, "r") as zf:
        names = zf.namelist()
        assert names[0] == "mimetype"
        info = zf.getinfo("mimetype")
        assert info.compress_type == zipfile.ZIP_STORED
        assert zf.read("mimetype") == b"application/epub+zip"
        assert "META-INF/container.xml" in names
        assert "OEBPS/package.opf" in names
        assert "OEBPS/nav.xhtml" in names
        assert "OEBPS/toc.ncx" in names
        assert "OEBPS/styles.css" in names

        # Every XML / XHTML file inside the EPUB must parse cleanly
        for name in names:
            if name.endswith((".xml", ".xhtml", ".opf", ".ncx")):
                ET.fromstring(zf.read(name).decode("utf-8"))

        # Check centered mantra-card table styling (no mantra tag label) & visible page number footer
        last_page_xhtml = zf.read(f"OEBPS/page_{res.epub_page_count:04d}.xhtml").decode("utf-8")
        assert 'class="mantra-card"' in last_page_xhtml
        assert 'class="mantra-line"' in last_page_xhtml
        assert 'class="mantra-tag"' not in last_page_xhtml
        assert ">मंत्र</div>" not in last_page_xhtml
        assert "text-align:center" in last_page_xhtml
        assert f'class="page-footer">{res.epub_page_count}</div>' in last_page_xhtml


def test_epub_flow_mode_combines_short_pages(tmp_path: Path):
    txt_file = tmp_path / "short.txt"
    txt_file.write_text(
        "=== Page 1 ===\nFirst short page text.\n\n"
        "=== Page 2 ===\nSecond short page text.\n",
        encoding="utf-8",
    )
    res = build_epub_from_text(
        EpubBuildOptions(
            txt_path=str(txt_file),
            output_path=str(tmp_path / "flow.epub"),
            max_chars_per_page=1000,
            max_lines_per_page=25,
            flow_pages=True,
        )
    )
    assert res.epub_page_count == 1
    assert res.mappings[0].epub_label == "epub.p1"
    assert res.mappings[1].epub_label == "epub.p1"
    assert res.mappings[0].status == "combined"


def test_cli_to_epub_command(tmp_path: Path):
    runner = CliRunner()
    txt_file = tmp_path / "cli_book.txt"
    txt_file.write_text(
        "=== Page 1 ===\n" + ("Long sentence for mobile phone testing. " * 25) + "\n\n"
        "=== Page 2 ===\nSecond page text.\n",
        encoding="utf-8",
    )
    out_epub = tmp_path / "cli_mobile.epub"
    r = runner.invoke(
        cli_app,
        ["to-epub", str(txt_file), "-o", str(out_epub), "--max-chars", "500", "--max-lines", "18"],
    )
    assert r.exit_code == 0
    assert out_epub.exists()
    assert tmp_path.joinpath("cli_mobile_page_map.txt").exists()
    assert "epub.p1-" in r.stdout


def test_web_api_epub_endpoint(tmp_path: Path):
    txt_file = tmp_path / "web_source.txt"
    txt_file.write_text(
        "=== Page 1 ===\n" + ("Sample book content for mobile reading. " * 22) + "\n\n"
        "=== Page 2 ===\nClosing page notes.\n",
        encoding="utf-8",
    )
    web_app = create_app(data_dir=tmp_path / "data")
    client = TestClient(web_app)

    with txt_file.open("rb") as fh:
        resp = client.post(
            "/api/epub",
            files={"file": ("web_source.txt", fh, "text/plain")},
            data={
            "title": "Web Mobile Book",
            "max_chars": "500",
            "max_lines": "18",
            "flow_pages": "false",
        },
        )
    assert resp.status_code == 200
    data = resp.json()
    epub_id = data["epub_id"]
    assert data["source_page_count"] == 2
    assert data["epub_page_count"] >= 3
    assert data["mappings"][0]["epub_label"].startswith("epub.p1-")

    dl_epub = client.get(f"/api/epub/{epub_id}/download")
    assert dl_epub.status_code == 200
    assert dl_epub.content[:2] == b"PK"  # ZIP magic bytes

    dl_map = client.get(f"/api/epub/{epub_id}/map")
    assert dl_map.status_code == 200
    assert "Source-to-EPUB Page Mapping Log" in dl_map.text
    assert data["mappings"][0]["epub_label"] in dl_map.text


def test_unwrap_prose_preserves_shloka_dandas():
    from bookmaker.epub_builder import unwrap_prose_lines

    prose = "यह प्रथम पंक्ति है\nजो अगली पंक्ति में टूट गई\nऔर यहाँ समाप्त होती है।"
    unwrapped = unwrap_prose_lines(prose)
    assert "\n" not in unwrapped
    assert "यह प्रथम पंक्ति है जो अगली पंक्ति में टूट गई" in unwrapped

    shloka = "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः ।\nमामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय ॥"
    assert "\n" in unwrap_prose_lines(shloka)


def test_cli_e2c_single_and_multi_txt_array(tmp_path: Path):
    import pymupdf as fitz

    runner = CliRunner()
    pdf = tmp_path / "dense_book.pdf"
    doc = fitz.open()
    for i in range(1, 12):
        p = doc.new_page(width=595, height=842)
        text = "\n".join(
            [f"Page {i} line {j}: This is substantial English book content for e2c testing." for j in range(1, 8)]
        )
        p.insert_text((72, 120), text, fontsize=11)
    doc.save(str(pdf))
    doc.close()

    # 1) Single-chunk e2c: -i n -p 4-6
    out_single = tmp_path / "single.epub"
    txt_dir_1 = tmp_path / "txts_single"
    r1 = runner.invoke(
        cli_app,
        ["e2c", str(pdf), "-i", "n", "-p", "4-6", "-o", str(out_single), "--txt-dir", str(txt_dir_1)],
    )
    assert r1.exit_code == 0, r1.stdout
    assert out_single.exists()
    chunks_1 = sorted(txt_dir_1.glob("*.txt"))
    assert len(chunks_1) == 1
    map_1 = tmp_path.joinpath("single_page_map.txt").read_text(encoding="utf-8")
    assert "Page 4" in map_1 and "Page 6" in map_1
    assert "Page 3" not in map_1 and "Page 7" not in map_1

    # 2) Multi-chunk e2c array rollover: -i n -p 4-10 with small --max-txt-chars
    out_multi = tmp_path / "multi.epub"
    txt_dir_2 = tmp_path / "txts_multi"
    r2 = runner.invoke(
        cli_app,
        [
            "e2c",
            str(pdf),
            "-i", "n",
            "-p", "4-10",
            "-o", str(out_multi),
            "--txt-dir", str(txt_dir_2),
            "--max-txt-chars", "600",
        ],
    )
    assert r2.exit_code == 0, r2.stdout
    assert out_multi.exists()
    chunks_2 = sorted(txt_dir_2.glob("*.txt"))
    assert len(chunks_2) >= 3  # Multiple intermediate TXT files tracked as array!
    map_2 = tmp_path.joinpath("multi_page_map.txt").read_text(encoding="utf-8")
    assert f"{len(chunks_2)} files" in map_2
    for pnum in range(4, 11):
        assert f"Page {pnum} " in map_2


def test_epub_mantra_centered_in_mupdf_and_heading_kept_with_mantra(tmp_path: Path):
    import pymupdf as fitz

    txt_file = tmp_path / "mantra_keep.txt"
    filler = "Normal introductory English prose paragraph to push heading toward the page bottom. " * 10
    txt_file.write_text(
        f"=== Page 1 ===\n{filler}\n\n\n"
        "Sacred Heading\n"
        "First centered mantra verse line one.\n"
        "Second shorter mantra line two.\n\n\n"
        "Closing commentary paragraph after the mantra.",
        encoding="utf-8",
    )
    out_epub = tmp_path / "centered.epub"
    build_epub_from_text(
        EpubBuildOptions(
            txt_path=str(txt_file),
            output_path=str(out_epub),
            max_chars_per_page=900,
            max_lines_per_page=20,
        )
    )

    doc = fitz.open(str(out_epub))
    heading_page = None
    mantra_page = None
    mantra_card_fill = None
    for pno, page in enumerate(doc):
        pw = page.rect.width
        mid = pw / 2.0
        full_text = " ".join(page.get_text("text").split())
        if "Sacred Heading" in full_text:
            heading_page = pno
        if "First centered mantra" in full_text:
            mantra_page = pno
            for dr in page.get_drawings():
                if dr.get("fill") and dr["rect"].height > 20:
                    mantra_card_fill = dr["rect"]
                    break
        for b in page.get_text("dict")["blocks"]:
            if b.get("type") != 0:
                continue
            for ln in b["lines"]:
                txt = "".join(s["text"] for s in ln["spans"]).strip()
                x0, _, x1, _ = ln["bbox"]
                cx = (x0 + x1) / 2.0
                if "Sacred Heading" in txt or (
                    pno == mantra_page and txt and ("mantra" in txt or "shorter" in txt or "line" in txt)
                ):
                    assert abs(cx - mid) <= 2.0, f"Line not centered: {txt!r} cx={cx}, mid={mid}"
    doc.close()

    assert heading_page is not None
    assert mantra_page == heading_page
    assert mantra_card_fill is not None
    # Card box itself must be dead-center AND narrower than full page width (reactive!)
    assert abs((mantra_card_fill.x0 + mantra_card_fill.x1) / 2.0 - 200.0) <= 2.0
    assert mantra_card_fill.width < 360.0


def test_short_standalone_statements_centered():
    from bookmaker.epub_builder import is_short_centered_statement

    assert is_short_centered_statement("श्री स्मरणम्‌") is True
    assert is_short_centered_statement("ॐ नमः शिवाय") is True
    assert is_short_centered_statement("Chapter One") is True
    # Must NOT center continuations or intro lines ending in '--'
    assert is_short_centered_statement("है। तंत्रशास्त्र में इसकी त्रिपुटी") is False
    assert is_short_centered_statement("जैसा कि स्पन्दकारिका में कहा गया है--") is False
    assert is_short_centered_statement("A very long paragraph sentence that clearly spans more than a single short line and must stay justified.") is False


def test_to_epub_merges_folder_of_txt_files_naturally(tmp_path: Path):
    folder = tmp_path / "book_chunks"
    folder.mkdir()
    (folder / "part_10.txt").write_text("=== Page 10 ===\nContent of chapter ten.\n", encoding="utf-8")
    (folder / "part_2.txt").write_text("=== Page 2 ===\nContent of chapter two.\n", encoding="utf-8")
    (folder / "part_1.txt").write_text("=== Page 1 ===\nContent of chapter one.\n", encoding="utf-8")
    # Old mapping log inside the same folder must be skipped!
    (folder / "old_page_map.txt").write_text("# b_bookmaker — Source-to-EPUB Page Mapping Log\n", encoding="utf-8")

    runner = CliRunner()
    out_epub = tmp_path / "merged_book.epub"
    r = runner.invoke(cli_app, ["to-epub", str(folder), "-o", str(out_epub)])
    assert r.exit_code == 0, r.stdout
    assert out_epub.exists()

    map_txt = tmp_path.joinpath("merged_book_page_map.txt").read_text(encoding="utf-8")
    assert "3 files (part_1.txt, part_2.txt, part_10.txt)" in map_txt
    assert "old_page_map.txt" not in map_txt
    assert map_txt.index("Page 1 ") < map_txt.index("Page 2 ") < map_txt.index("Page 10 ")

    # Web API local folder merge
    web_app = create_app(data_dir=tmp_path / "web_data")
    client = TestClient(web_app)
    resp = client.post("/api/epub", data={"local_path": str(folder)})
    assert resp.status_code == 200
    assert resp.json()["source_page_count"] == 3





