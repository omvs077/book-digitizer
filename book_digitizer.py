#!/usr/bin/env python3
"""
book_digitizer.py — Convert a photographed/scanned book PDF into structured,
retrievable text, per language.

Pipeline:
  1. Render each PDF page to an image (PyMuPDF).
  2. Preprocess (deskew, denoise, contrast) with OpenCV — this fixes most of
     what people blame on "bad OCR," since photographed pages are usually the
     real problem, not the OCR engine.
  3. Run Tesseract OCR with per-word confidence scores.
  4. Emit a Markdown file per book with page breaks, PLUS a low-confidence
     report (words below a threshold, with page/position) so correction effort
     goes exactly where it's needed instead of a blind re-read of every page.

100% local — no API calls, no cost, no rate limits. Requires:
  - tesseract-ocr + the relevant language pack(s) (e.g. tesseract-ocr-hin)
  - pip install pytesseract opencv-python-headless pymupdf pillow

Usage:
  python book_digitizer.py input.pdf --lang hin --out ./output --book-name "grammar_book_1"

  --lang accepts Tesseract language codes, and multiple with +:
    eng | hin | mar | tel   (MVP set)
    e.g. --lang mar+eng for a book mixing a target language with English translations —
    common in grammar/reference books, and important: mixing languages without the
    combined pack does NOT just skip the other language, it garbles both.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from PIL import Image
import pymupdf as fitz

LOW_CONFIDENCE_THRESHOLD = 60  # Tesseract confidence is 0-100 per word


def render_pdf_to_images(pdf_path: Path, dpi: int = 300):
    """Yield (page_number, PIL.Image) for every page in the PDF at a high enough
    DPI for OCR accuracy — 300 is the standard floor for reliable text recognition."""
    doc = fitz.open(pdf_path)
    zoom = dpi / 72
    matrix = fitz.Matrix(zoom, zoom)
    for i, page in enumerate(doc):
        pix = page.get_pixmap(matrix=matrix)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        yield i + 1, img
    doc.close()


def preprocess_image(pil_img: Image.Image, target_min_width: int = 2000, contrast_boost: float = 1.0) -> Image.Image:
    """Deskew + illumination-correct + denoise + binarize. This is the step that
    actually prevents most 'OCR mistakes' on photographed (not flatbed-scanned) pages —
    real book photos almost always have uneven lighting (shadow from the phone, a hand,
    an angled light source), and a naive global threshold turns that into solid noise.

    Also upscales low-resolution inputs first. This matters more than people expect:
    a screenshot of a PDF viewer (as opposed to a proper 300dpi page render) is often
    well under 100 effective ppi, and Tesseract's accuracy falls off sharply below
    roughly 150-200 ppi. Confirmed directly during testing — the same page went from
    unusable to ~90% accurate purely by upscaling before the rest of the pipeline ran.

    contrast_boost: gamma correction applied before illumination correction. Leave at
    1.0 for normal scans; use ~1.4-1.8 for faint/worn archival pages where the ink has
    lightened with age — this is the "increase contrast" knob for the degraded-tier books.
    """
    img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)

    if img.shape[1] < target_min_width:
        scale = target_min_width / img.shape[1]
        img = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)),
                          interpolation=cv2.INTER_LANCZOS4)

    if contrast_boost != 1.0:
        normalized = img.astype(np.float32) / 255.0
        img = (np.power(normalized, 1.0 / contrast_boost) * 255).astype(np.uint8)

    # --- Illumination correction (shading correction) ---
    # Estimate the background lighting via a heavily blurred copy, then divide it out.
    # This is what actually fixes uneven-lighting scans, which a global Otsu threshold cannot.
    background = cv2.GaussianBlur(img, (0, 0), sigmaX=25, sigmaY=25)
    img = cv2.divide(img, background, scale=255)

    # Denoise
    img = cv2.fastNlMeansDenoising(img, h=10)

    # Adaptive threshold (local, not global) — robust to any residual lighting variation
    img = cv2.adaptiveThreshold(
        img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, blockSize=35, C=15
    )

    # Morphological opening — removes isolated speckle noise (salt noise from the sensor/
    # compression) that survives thresholding and would otherwise get OCR'd as garbage
    # "text" in blank areas of the page. This is what was causing junk output on empty
    # regions during testing — worth keeping as a deliberate, documented step.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    img = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)

    # Deskew: find the dominant text angle and rotate to correct it
    coords = np.column_stack(np.where(img < 255))
    if len(coords) > 100:  # skip near-blank pages
        angle = cv2.minAreaRect(coords)[-1]
        angle = -(90 + angle) if angle < -45 else -angle
        if abs(angle) > 0.1:  # skip negligible corrections
            (h, w) = img.shape
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_REPLICATE)

    return Image.fromarray(img)


def ocr_page(pil_img: Image.Image, lang: str):
    """Returns (full_text, list_of_low_confidence_words). Full text is reconstructed
    from confidence-scored words (not raw image_to_string) so that pure-noise regions
    — e.g. blank areas with leftover scan grain — don't inject garbage strings into
    the 'clean' output. Genuinely low-confidence real words still get flagged for
    review via the separate report; they aren't silently dropped, just marked."""
    data = pytesseract.image_to_data(pil_img, lang=lang, output_type=pytesseract.Output.DICT)

    n = len(data["text"])
    low_conf = []
    lines = {}  # (block, par, line) -> list of (left, word)

    for i in range(n):
        word = data["text"][i].strip()
        conf = int(data["conf"][i]) if data["conf"][i] not in ("-1", -1) else -1
        if not word:
            continue

        # Drop near-zero-confidence tokens entirely from reconstructed text — these are
        # almost always noise artifacts, not real (if garbled) words. Tesseract's own
        # confidence for actual garbled words is usually higher than pure noise scores.
        if conf != -1 and conf < 10:
            continue

        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append((data["left"][i], word))

        if 0 <= conf < LOW_CONFIDENCE_THRESHOLD:
            low_conf.append({"word": word, "confidence": conf,
                              "left": data["left"][i], "top": data["top"][i]})

    reconstructed_lines = []
    for key in sorted(lines.keys()):
        words_in_line = sorted(lines[key], key=lambda t: t[0])
        reconstructed_lines.append(" ".join(w for _, w in words_in_line))
    full_text = "\n".join(reconstructed_lines)

    return full_text, low_conf


def digitize_book(pdf_path: Path, lang: str, out_dir: Path, book_name: str, contrast_boost: float = 1.0):
    out_dir.mkdir(parents=True, exist_ok=True)
    md_lines = [f"# {book_name}\n", f"_Digitized from `{pdf_path.name}` — language pack: `{lang}`_\n"]
    low_confidence_report = {"book": book_name, "language": lang, "pages": []}

    for page_num, raw_img in render_pdf_to_images(pdf_path):
        print(f"  Processing page {page_num}...", file=sys.stderr)
        clean_img = preprocess_image(raw_img, contrast_boost=contrast_boost)
        text, low_conf_words = ocr_page(clean_img, lang)

        md_lines.append(f"\n---\n### Page {page_num}\n")
        md_lines.append(text.strip() if text.strip() else "_[blank or unrecognized page]_")

        if low_conf_words:
            low_confidence_report["pages"].append({
                "page": page_num,
                "flagged_word_count": len(low_conf_words),
                "words": low_conf_words,
            })

    md_path = out_dir / f"{book_name}.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    report_path = out_dir / f"{book_name}_low_confidence_report.json"
    report_path.write_text(json.dumps(low_confidence_report, ensure_ascii=False, indent=2), encoding="utf-8")

    total_flagged = sum(p["flagged_word_count"] for p in low_confidence_report["pages"])
    print(f"\nDone: {md_path}")
    print(f"Low-confidence report: {report_path}  ({total_flagged} words flagged for review)")
    return md_path, report_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Digitize a scanned/photographed book PDF into structured Markdown.")
    parser.add_argument("pdf", type=Path, help="Path to the source PDF")
    parser.add_argument("--lang", required=True, help="Tesseract language code(s), e.g. hin, mar, tel, eng, or hin+eng")
    parser.add_argument("--out", type=Path, default=Path("./output"), help="Output directory")
    parser.add_argument("--book-name", required=True, help="Short slug name for this book, used in output filenames")
    parser.add_argument("--contrast-boost", type=float, default=1.0,
                         help="Gamma boost for faint/worn archival scans. 1.0 = off. Try 1.4-1.8 for old, low-contrast books.")
    args = parser.parse_args()

    digitize_book(args.pdf, args.lang, args.out, args.book_name, contrast_boost=args.contrast_boost)
