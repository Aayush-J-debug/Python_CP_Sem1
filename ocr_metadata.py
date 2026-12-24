 
import re
import sys

import cv2
import numpy as np

_reader = None  # loaded once, on first use

MONTHS = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
YEAR = r"(?:199\d|20[01]\d|202[0-6])"   # 1990 to 2026

# Full dates are tried first, a lone year is the last choice
DATE_PATTERNS = [
    rf"\b\d{{1,2}}[/.-]\d{{1,2}}[/.-]{YEAR}\b",          # 3/15/2019
    rf"\b{YEAR}[/.-]\d{{1,2}}[/.-]\d{{1,2}}\b",          # 2019-03-15
    rf"\b\d{{1,2}}\s+{MONTHS}\s+{YEAR}\b",               # 15 March 2019
    rf"\b{MONTHS}\s+(?:\d{{1,2}},?\s+)?{YEAR}\b",        # March 2019
    rf"\b{YEAR}\b(?!\s*(?:km|m|ft|mi)\b)",               # 2019 (but not "2000 m")
]


def get_reader():
    """Create the EasyOCR reader only when it is first needed."""
    global _reader
    if _reader is None:
        import easyocr
        _reader = easyocr.Reader(["en"], gpu=False)
    return _reader


def read_footer(img):
    """Return all the text found in the bottom 15% of a BGR image."""
    height = img.shape[0]
    footer = img[int(height * 0.85):, :]
    # Enlarging small text makes OCR more accurate
    if footer.shape[1] < 2000:
        footer = cv2.resize(footer, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    return " ".join(get_reader().readtext(footer, detail=0))


def find_date(text):
    # Drop copyright years such as "(c) 2024 Google" or "2024 Maxar"
    text = re.sub(rf"(?:©|\(c\)|@)\s*{YEAR}", " ", text, flags=re.IGNORECASE)
    text = re.sub(rf"\b{YEAR}\s+(?=google|maxar|airbus|cnes)", " ", text,
                  flags=re.IGNORECASE)
    for pattern in DATE_PATTERNS:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(0)
    return "Unknown Date"


def find_scale(text):
    # "elev 12 m" and "eye alt 1.5 km" are heights, not the map scale
    text = re.sub(r"\b(?:elev|elevation|alt)\b\.?\s*:?\s*[\d.,]+\s*(?:km|m|ft|mi)\b",
                  " ", text, flags=re.IGNORECASE)
    match = re.search(r"(?<![\d.,])(\d+(?:[.,]\d+)?)\s*(km|ft|mi|m)\b", text,
                      flags=re.IGNORECASE)
    if match:
        return f"{match.group(1)} {match.group(2).lower()}"
    return "N/A"


def extract_metadata(before_img, after_img):
    """Return {'before_date': str, 'after_date': str, 'scale': str}. Never crashes."""
    result = {"before_date": "Unknown Date", "after_date": "Unknown Date", "scale": "N/A"}
    for key, img in (("before_date", before_img), ("after_date", after_img)):
        try:
            text = read_footer(img)
            result[key] = find_date(text)
            if result["scale"] == "N/A":
                result["scale"] = find_scale(text)
        except Exception as error:
            print(f"Warning: OCR failed for {key}: {error}")
    return result


if __name__ == "__main__":
    if len(sys.argv) == 3:
        before = cv2.imread(sys.argv[1])
        after = cv2.imread(sys.argv[2])
        if before is None or after is None:
            sys.exit("Could not open one of the images. Check the paths.")
        print(extract_metadata(before, after))
    else:
        clean = np.full((800, 1200, 3), 90, dtype=np.uint8)
        with_text = clean.copy()
        cv2.putText(with_text, "Imagery Date: 3/15/2019    500 m", (40, 760),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        print("With text:", extract_metadata(with_text, with_text))
        print("No text:  ", extract_metadata(clean, clean))