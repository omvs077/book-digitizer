# Book Digitizer

Converts photographed/scanned book PDFs into structured, searchable Markdown —
the research tool for extracting grammar/vocabulary source material before content
authoring begins. 100% local, no API cost, no rate limits.

## What's in this folder
- `book_digitizer.py` — the pipeline (preprocess → OCR → structured output + low-confidence report)
- `batch_digitize.py` — process a whole shelf of books in one run, driven by a manifest file (recommended for a dozen+ books — see below)
- `make_test_sample.py` — generates a synthetic degraded test page (used to validate the pipeline below)
- `sample_book.pdf`, `clean_reference.png`, `degraded_scan.png` — the test artifacts from that validation

## Setup (already done in this environment, listed here for your own machine)
```bash
sudo apt-get install tesseract-ocr tesseract-ocr-hin tesseract-ocr-mar tesseract-ocr-tel
pip install pytesseract opencv-python-headless pymupdf pillow
```
Add more language packs as you move into Phase 2 (e.g. `tesseract-ocr-tam`, `tesseract-ocr-kan`, `tesseract-ocr-ben`, `tesseract-ocr-pan`; Sanskrit/Nepali reuse Devanagari, already covered by `hin`).

## Usage — single book
```bash
python book_digitizer.py your_book.pdf --lang hin --out ./output --book-name "hindi_grammar_vol1"
```
- `--lang`: Tesseract language code — `hin`, `mar`, `tel`, `eng`, or combined e.g. `mar+eng` for bilingual books (grammar/reference books mixing target-language text with English explanation are common — using the combined pack matters, see "Real-world findings" below)
- `--contrast-boost`: optional gamma boost (try 1.4–1.8) for faint/worn archival scans
- Output: `<book-name>.md` (structured, page-tagged text) + `<book-name>_low_confidence_report.json` (flagged words + page/position, for targeted correction)

## Usage — batch (recommended for a full shelf of books)
Create a `books_manifest.json` next to your PDFs:
```json
[
  {"file": "marathi_grammar_navalkar.pdf", "lang": "mar+eng", "book_name": "marathi_grammar_navalkar"},
  {"file": "telugu_andhra_vyakaranamu.pdf", "lang": "tel", "book_name": "telugu_vyakaranamu", "contrast_boost": 1.6},
  {"file": "bengali_intensive_course.pdf", "lang": "ben+eng", "book_name": "bengali_intensive"}
]
```
Then:
```bash
python batch_digitize.py books_manifest.json --out ./output
```
Runs the whole shelf in one command. One bad/corrupt PDF is logged and skipped, not fatal to the rest of the batch — check `_batch_summary.json` afterward for anything that failed.

## Real-world findings (from testing against actual book pages, not just synthetic samples)
Two things mattered more than expected when testing against real scanned pages:
1. **Resolution matters enormously.** A page rendered well under ~150 ppi (e.g. a screenshot rather than a proper scan/PDF render) can go from unusable to ~90% accurate purely from upscaling before OCR — this is now automatic in the pipeline (`target_min_width`, default 2000px), but a genuinely low-DPI source PDF will still underperform a properly scanned one. If a book was digitized by a third party (e.g. an archive.org-style project), check whether a higher-resolution version exists before spending correction effort on a possibly-avoidable low-res copy.
2. **Bilingual books need the combined language pack.** Grammar/reference books that mix target-language script with italic English translations will garble *both* languages if you run a single-language pack — use `mar+eng`, `tel+eng`, etc. whenever a book has this structure.

## Validated with a synthetic test (see this session's work)
Ran against a deliberately degraded page (skewed, noisy, unevenly lit — simulating a phone photo) with known ground-truth text. Found and fixed two real bugs in the process:
1. **Global (Otsu) thresholding failed on uneven lighting** — a dark corner from simulated shadow turned into solid noise. Fixed with illumination correction (background estimation + division) before adaptive (local) thresholding.
2. **Residual speckle noise in blank page regions got OCR'd as garbage text.** Fixed with a morphological opening pass, plus reconstructing the "clean" text from confidence-scored words instead of raw `image_to_string` (near-zero-confidence tokens are dropped rather than included as noise).

**Result after fixes:** ~90%+ word-level accuracy on the degraded test page — most lines matched the ground truth exactly.

**Important limitation to know going in:** the low-confidence report catches *some* errors but not all — Tesseract can be "confidently wrong" on a misread character (e.g. two visually similar Devanagari letters), so a moderate confidence score doesn't guarantee correctness. Don't treat un-flagged text as verified; the flagged list narrows where to look first, it doesn't replace a read-through.

## Recommended workflow from here (low-token — everything heavy runs locally, not in chat)
1. Run `batch_digitize.py` locally against your real, downloaded PDFs — this costs nothing and uses no chat tokens; it's just Python running on your machine.
2. **Don't paste whole books into chat.** For each book, open its `_low_confidence_report.json` — that's already a short, targeted list of exactly what needs a second look, with page numbers. Paste *only those flagged excerpts* (a few lines of surrounding context each) into a chat with me for correction, not the full page or book.
3. Given you have multiple books per language, treat OCR errors probabilistically rather than perfecting each book individually: if one book's OCR is shaky on a passage, a second book covering the same grammar point is often cleaner, and you can just prefer the better source rather than manually fixing the worse one. This is a real efficiency gain from your redundancy strategy — use it deliberately rather than correcting every book to the same standard.
4. Once a book's Markdown is "good enough" (not perfect — good enough to draft `learning_items` from), move on rather than polishing further. Content quality gets a second pass anyway when it's actually mapped into the curriculum schema.
