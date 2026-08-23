#!/usr/bin/env python3
"""
batch_digitize.py — Process a whole shelf of books in one run, driven by a manifest file.
One bad/corrupt PDF doesn't kill the batch — failures are logged and skipped.

Usage:
  python batch_digitize.py books_manifest.json --out ./output

books_manifest.json:
[
  {"file": "marathi_grammar_navalkar.pdf", "lang": "mar+eng", "book_name": "marathi_grammar_navalkar"},
  {"file": "telugu_andhra_vyakaranamu.pdf", "lang": "tel", "book_name": "telugu_andhra_vyakaranamu", "contrast_boost": 1.6},
  {"file": "bengali_intensive_course.pdf", "lang": "ben+eng", "book_name": "bengali_intensive_course"}
]

"file" paths are resolved relative to the manifest's own directory, so you can keep
the manifest next to your books folder without fiddling with absolute paths.
"contrast_boost" is optional per-book (defaults to 1.0) — bump it for faint/worn
archival scans, per the same option in book_digitizer.py.
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

from book_digitizer import digitize_book


def run_batch(manifest_path: Path, out_dir: Path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = manifest_path.parent

    results = {"succeeded": [], "failed": []}

    for i, entry in enumerate(manifest, 1):
        book_name = entry["book_name"]
        pdf_path = (base_dir / entry["file"]).resolve()
        lang = entry["lang"]
        contrast_boost = entry.get("contrast_boost", 1.0)

        print(f"\n[{i}/{len(manifest)}] {book_name}  ({pdf_path.name}, lang={lang})", file=sys.stderr)

        if not pdf_path.exists():
            print(f"  SKIPPED — file not found: {pdf_path}", file=sys.stderr)
            results["failed"].append({"book_name": book_name, "reason": "file not found"})
            continue

        try:
            digitize_book(pdf_path, lang, out_dir, book_name, contrast_boost=contrast_boost)
            results["succeeded"].append(book_name)
        except Exception as e:
            print(f"  FAILED — {e}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            results["failed"].append({"book_name": book_name, "reason": str(e)})
            continue  # one bad book should never stop the rest of the shelf

    summary_path = out_dir / "_batch_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\n{'='*50}")
    print(f"Done: {len(results['succeeded'])} succeeded, {len(results['failed'])} failed.")
    if results["failed"]:
        print("Failed books (see _batch_summary.json for details):")
        for f in results["failed"]:
            print(f"  - {f['book_name']}: {f['reason']}")
    print(f"Summary written to: {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Digitize a batch of books from a manifest file.")
    parser.add_argument("manifest", type=Path, help="Path to books_manifest.json")
    parser.add_argument("--out", type=Path, default=Path("./output"), help="Output directory")
    args = parser.parse_args()

    run_batch(args.manifest, args.out)
