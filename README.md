# b_bookmaker

Draft book text retrieval tool for **direct digital** and **scanned image** PDFs supporting **English**, **Hindi (Devanagari)**, **Sanskrit (Devanagari)**, and **Sanskrit (IAST)** literature — with both an interactive **CLI** and a local **Web App**.

## Features

- **Smart hybrid detection**: Inspects representative pages of each PDF to decide whether text is directly extractable or requires OCR (even handling mixed books where some pages are digital and others are scanned or garbled).
- **Language & script detection**: Detects English, Hindi, Sanskrit (Devanagari), Sanskrit (IAST diacritics like `ā ī ū ṛ ṃ ḥ ṭ ḍ ṇ ś ṣ`), and bilingual/commentary combinations — and asks you to confirm before extracting.
- **Page range selection**: Process large books in manageable chunks (e.g., pages `1–25`, then `26–50`).
- **Live progress tracking**: Shows percentage, pages completed, mode used per page (`direct` vs `ocr`), elapsed time, speed, ETA, word count, and average OCR confidence.
- **Graceful cancellation**: Stop a long extraction anytime (Ctrl+C in CLI or **Stop & Save Partial** in Web UI) without losing completed pages.
- **Draft proofreading workflow**: Saves clean UTF-8 `.txt` drafts with page boundary markers (`=== Page N ===`), plus an editable preview & download screen in the web app.
- **Pluggable OCR backends**: Uses **Tesseract OCR** (recommended, offline, high accuracy with `tessdata_best`) with optional **EasyOCR** pure-Python fallback.

## Installation

### Prerequisites

- **Python 3.11+** (recommended: managed via [`uv`](https://docs.astral.sh/uv/))
- **Tesseract OCR** (optional for direct-text PDFs; required for scanned image PDFs)

### 1. Create Environment & Install Package

From the project root (`d:\Projects\Bindsols\b_bookmaker`):

```powershell
uv venv --python 3.12
uv pip install -e ".[dev]"
```

*(Optional)* Install the pure-Python EasyOCR fallback backend:

```powershell
uv pip install -e ".[easyocr]"
```

*(Optional)* Activate the virtual environment in your shell so you can call `bookmaker` directly instead of `.venv\Scripts\bookmaker.exe`:

```powershell
.venv\Scripts\activate
```

### 2. Enable OCR for Scanned PDFs (Recommended)

Direct-text PDFs work immediately with zero OCR setup. For **scanned image PDFs** (English, Hindi, Sanskrit, and Sanskrit IAST):

1. Install Tesseract OCR on Windows:
   ```powershell
   winget install UB-Mannheim.TesseractOCR
   ```
   *(If you install to a custom location, set the `TESSERACT_CMD` environment variable to your `tesseract.exe` path.)*

2. Download high-accuracy `tessdata_best` language models (`eng`, `hin`, `san`, `lat` for IAST) into `./tessdata/`:
   ```powershell
   .venv\Scripts\bookmaker.exe setup-tessdata
   ```

3. Verify your environment and installed OCR languages:
   ```powershell
   .venv\Scripts\bookmaker.exe doctor
   ```

### 3. Quick Verification

```powershell
.venv\Scripts\bookmaker.exe version
.venv\Scripts\pytest.exe -v
```

## Usage

### Interactive CLI

Analyze a PDF, confirm detected language and page range, and extract with a live progress bar:

```powershell
.venv\Scripts\bookmaker extract path\to\book.pdf
```

Non-interactive range extraction:

```powershell
.venv\Scripts\bookmaker extract path\to\book.pdf --lang san+eng --start 1 --end 25 --output gita_ch1.txt --yes
```

Inspect a PDF or folder of page images without extracting:

```powershell
.venv\Scripts\bookmaker analyze path\to\book.pdf
.venv\Scripts\bookmaker analyze path\to\scanned_pages_folder
```

Extract directly from a **folder of scanned page images** (`.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.bmp`, `.webp` — naturally sorted so `page_2.jpg` precedes `page_10.jpg`):

```powershell
.venv\Scripts\bookmaker.exe extract path\to\scanned_pages_folder -i n -p 1-10
.venv\Scripts\bookmaker.exe e2c path\to\scanned_pages_folder -i n -p 1-10
```

### Convert TXT to Mobile EPUB (with Page Mapping Log)

Convert any draft/reviewed `.txt` file into a mobile-optimized **EPUB 3** file with smart screen-sized pagination, visible page numbers, mantra styling, and a trace log (`<name>_page_map.txt`, e.g. `Page 1 -> epub.p1-2`):

```powershell
.venv\Scripts\bookmaker.exe to-epub path\to\book_draft.txt
.venv\Scripts\bookmaker.exe to-epub path\to\drafts_folder
```
*(Passing a folder naturally sorts and merges all `.txt` files inside into a single EPUB, automatically skipping `*_page_map.txt` logs.)*

Customize book metadata or phone page density:

```powershell
.venv\Scripts\bookmaker.exe to-epub path\to\book_draft.txt -o mobile.epub --title "Mantra Mahayoga" --max-chars 2200 --max-lines 42
```

By default, consecutive source pages flow cleanly to fill each screen without wasted space while still tracking exact page mappings. Use `--no-flow` to force a hard page break between every source page.

### Extract & Convert Pipeline (`e2c`)

Extract a PDF directly into one or more tracked `.txt` draft files (automatically splitting into multiple `.txt` chunk files when a page range produces large text) and convert the entire array into a single mobile **EPUB 3** + `_page_map.txt`:

```powershell
.venv\Scripts\bookmaker.exe e2c d:\archieveorg\Mantra-Mahayoga.pdf -i n -p 4-10
```

Control chunk rollover with `--max-txt-chars` (default `40000`) or `--chunk-pages N`, and choose where intermediate drafts live with `--txt-dir`.

### Web App

Launch the local web dashboard:

```powershell
.venv\Scripts\bookmaker serve --port 8000
```

Open `http://127.0.0.1:8000` in your browser to drop a PDF (or enter a local path), review the analysis, confirm language & page range, watch real-time SSE progress, edit the draft inline, and download the `.txt` file.

## Running Tests

```powershell
.venv\Scripts\pytest -v
```
