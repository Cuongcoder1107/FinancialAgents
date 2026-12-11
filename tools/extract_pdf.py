"""Extract a PDF to a UTF-8 text file using the VietFinDocAgent OCR pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from fastapi import HTTPException, UploadFile

from main.app import extract_pdf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="path to the input PDF")
    parser.add_argument("-o", "--output", type=Path, help="output .txt or .md file")
    args = parser.parse_args()

    pdf = args.pdf
    output = args.output or pdf.with_name(f"{pdf.stem}_extracted.txt")
    if pdf.suffix.lower() != ".pdf" or not pdf.is_file():
        parser.error("the input must be an existing PDF file")
    if output.suffix.lower() not in {".txt", ".md"}:
        parser.error("the output extension must be .txt or .md")
    if output.exists() or not output.parent.is_dir():
        parser.error("the output must be a new file in an existing folder")

    try:
        with pdf.open("rb") as stream:
            response = extract_pdf(UploadFile(stream, filename=pdf.name))
        with output.open("xb") as stream:
            stream.write(response.body)
    except HTTPException as error:
        parser.exit(1, f"OCR: {error.detail}\n")
    except OSError as error:
        parser.exit(1, f"File error: {error}\n")

    print(f"Saved {output.resolve()}")


if __name__ == "__main__":
    main()
