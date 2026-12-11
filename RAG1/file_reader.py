import re
from pathlib import Path
from typing import List
import pymupdf


def extract_paragraph(pdf_path: str | Path) -> List[str]:
    paragraphs: List[str] = []

    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            blocks = page.get_text("blocks")

            # Sort top-to-bottom (y0 = b[1]), then left-to-right (x0 = b[0])
            blocks = sorted(blocks, key=lambda b: (b[1], b[0]))

            for block in blocks:
                # Filter out non-text blocks (e.g., images have block[6] == 1)
                if block[6] != 0:
                    continue

                text = block[4]

                # Replace internal newlines and multiple spaces with a single space
                text = re.sub(r"\s+", " ", text).strip()

                if text:
                    paragraphs.append(text)

    return paragraphs


# print(len(extract_paragraph("../pdfs/Penguins_ACL.pdf")))
