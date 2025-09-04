# backend/scanner/scanner.py
import re
import tempfile
import os
from pdf2image import convert_from_path
from PIL import Image
import pytesseract

# small helper: OCR a file (pdf or image) -> text
def ocr_file(file_path):
    text = ""
    if file_path.lower().endswith(".pdf"):
        pages = convert_from_path(file_path)
        for p in pages:
            text += pytesseract.image_to_string(p) + "\n"
    else:
        img = Image.open(file_path)
        text = pytesseract.image_to_string(img)
    return text

# parse common lab/vital names into floats
def parse_text_to_structured(text):
    patterns = {
        "heart_rate": r"(?:Heart\s*Rate|HR)[:\s]*([0-9]{2,3})",
        "resp_rate": r"(?:Respiratory\s*Rate|RR)[:\s]*([0-9]{1,2})",
        "spo2": r"(?:SpO2|Oxygen\s*Saturation)[:\s]*([0-9]{2})",
        "map": r"(?:MAP|Mean\s*Arterial\s*Pressure)[:\s]*([0-9]{2,3})",
        "temp": r"(?:Temperature|Temp)[:\s]*([0-9]{2}\.[0-9]|[0-9]{2})",
        "wbc": r"(?:WBC|White\s*Blood\s*Cells?)[:\s]*([0-9]+(?:\.[0-9]+)?)",
        "platelets": r"(?:Platelets?)[:\s]*([0-9]+(?:\.[0-9]+)?)",
        "lactate": r"(?:Lactate)[:\s]*([0-9]+(?:\.[0-9]+)?)",
        "creatinine": r"(?:Creatinine)[:\s]*([0-9]+(?:\.[0-9]+)?)",
        "bilirubin": r"(?:Bilirubin)[:\s]*([0-9]+(?:\.[0-9]+)?)",
        "glucose": r"(?:Glucose)[:\s]*([0-9]+(?:\.[0-9]+)?)"
    }
    out = {}
    for k, pat in patterns.items():
        m = re.search(pat, text, flags=re.IGNORECASE)
        out[k] = float(m.group(1)) if m else None
    return out

def scan_report_from_filelike(fileobj, filename):
    # write to temp file, run OCR, parse, delete temp
    suffix = os.path.splitext(filename)[1] or ".pdf"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        tmp.write(fileobj.read())
        tmp.close()
        text = ocr_file(tmp.name)
        structured = parse_text_to_structured(text)
    finally:
        os.unlink(tmp.name)
    return {"raw_text": text, "structured_data": structured}
