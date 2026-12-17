from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from io import BytesIO
from typing import Callable

import fitz
import numpy as np
from PIL import Image


FIELD_LABELS = {
    "vendor_name": "Vendor Name",
    "invoice_number": "Invoice Number",
    "invoice_date": "Invoice Date",
    "due_date": "Due Date",
    "po_number": "PO Number",
    "product_description": "Product Description",
    "quantity": "Quantity",
    "unit_price": "Unit Price",
    "tax": "Tax",
    "total_amount": "Total Amount",
    "payment_terms": "Payment Terms",
}

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_PDF_PAGES = 50


class InvoiceExtractionError(ValueError):
    """Raised when an uploaded document cannot be read or OCR'd."""


@lru_cache(maxsize=1)
def _ocr_engine():
    from rapidocr import RapidOCR

    return RapidOCR()


def _recognize_image(image: Image.Image) -> str:
    try:
        results = _ocr_engine()(np.asarray(image.convert("RGB")))
    except (OSError, RuntimeError, ValueError) as exc:
        raise InvoiceExtractionError(f"OCR could not read this image: {exc}") from exc

    if results is None or not results.txts:
        return ""
    return "\n".join(text.strip() for text in results.txts if text.strip())


def extract_invoice_text(
    file_bytes: bytes,
    file_name: str,
    progress: Callable[[float, str], None] | None = None,
) -> tuple[str, str]:
    if not file_bytes:
        raise InvoiceExtractionError("The uploaded file is empty.")
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise InvoiceExtractionError("The file is larger than the 20 MB upload limit.")

    extension = file_name.rsplit(".", 1)[-1].lower()
    if extension == "pdf":
        try:
            document = fitz.open(stream=file_bytes, filetype="pdf")
        except (fitz.FileDataError, RuntimeError, ValueError) as exc:
            raise InvoiceExtractionError(f"The PDF could not be opened: {exc}") from exc

        with document:
            if document.page_count > MAX_PDF_PAGES:
                raise InvoiceExtractionError(
                    f"This PDF has {document.page_count} pages; the limit is {MAX_PDF_PAGES}."
                )
            if document.page_count == 0:
                raise InvoiceExtractionError("The PDF contains no pages.")

            page_texts = []
            used_ocr = False
            for index, page in enumerate(document):
                text = page.get_text("text").strip()
                if len(re.sub(r"\s", "", text)) < 20:
                    pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
                    text = _recognize_image(image)
                    used_ocr = True
                page_texts.append(text)
                if progress:
                    progress((index + 1) / document.page_count, f"Reading page {index + 1} of {document.page_count}")

        extracted_text = "\n\n".join(text for text in page_texts if text).strip()
        if not extracted_text:
            raise InvoiceExtractionError("No readable text was found in the PDF.")
        method = "PDF text extraction + OCR" if used_ocr else "PDF text extraction"
        return extracted_text, method

    if extension in {"png", "jpg", "jpeg"}:
        try:
            with Image.open(BytesIO(file_bytes)) as image:
                if progress:
                    progress(0.2, "Running OCR on the image")
                extracted_text = _recognize_image(image)
        except (OSError, ValueError) as exc:
            raise InvoiceExtractionError(f"The image could not be opened: {exc}") from exc

        if progress:
            progress(1.0, "OCR complete")
        if not extracted_text:
            raise InvoiceExtractionError("No readable text was found in the image.")
        return extracted_text, "OCR"

    raise InvoiceExtractionError("Upload a PDF, PNG, JPG, or JPEG invoice.")


def _capture(text: str, pattern: str) -> str:
    match = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
    if not match:
        return ""
    return re.sub(r"\s{2,}", " ", match.group(1)).strip(" \t:;|-")


def _first_vendor_line(text: str) -> str:
    for line in text.splitlines():
        candidate = line.strip()
        if not candidate or len(candidate) > 100:
            continue
        if re.search(r"\b(?:invoice|tax invoice|statement|bill to|ship to)\b", candidate, re.I):
            continue
        if re.match(r"^(?:date|due date|invoice number|invoice no\.?|po number)\b", candidate, re.I):
            continue
        return candidate
    return ""


def extract_invoice_fields(text: str) -> dict[str, str]:
    """Extract common invoice fields from text returned by PDF extraction or OCR."""
    fields = {key: "" for key in FIELD_LABELS}
    fields["vendor_name"] = _capture(
        text, r"^\s*(?:vendor|supplier|billed\s+from|bill\s+from)\s*:\s*(.+?)\s*$"
    ) or _first_vendor_line(text)
    fields["invoice_number"] = _capture(
        text, r"^\s*invoice\s*(?:number|no\.?|#|id)\s*[:#-]\s*(.+?)\s*$"
    )
    fields["invoice_date"] = _capture(text, r"^\s*invoice\s+date\s*[:#-]\s*(.+?)\s*$")
    fields["due_date"] = _capture(text, r"^\s*due\s+date\s*[:#-]\s*(.+?)\s*$")
    fields["po_number"] = _capture(
        text,
        r"^\s*(?:p\.?\s*o\.?\s*(?:number|no\.?|#)?|purchase\s+order(?:\s+(?:number|no\.?|#))?)\s*[:#-]\s*(.+?)\s*$",
    )
    fields["product_description"] = _capture(
        text, r"^\s*(?:product\s+description|item\s+description|description|product|item)\s*[:#-]\s*(.+?)\s*$"
    )
    fields["quantity"] = _capture(
        text, r"^\s*(?:quantity|qty)\s*[:#-]\s*([\d,]+(?:\.\d+)?)\s*$"
    )
    fields["unit_price"] = _capture(
        text, r"^\s*(?:unit\s+price|price\s+per\s+unit|rate)\s*[:#-]\s*([$€£]?\s*[\d,]+(?:\.\d{1,2})?)\s*$"
    )
    fields["tax"] = _capture(
        text, r"^\s*(?:tax|vat|gst)\s*[:#-]\s*([$€£]?\s*[\d,]+(?:\.\d{1,2})?)\s*$"
    )
    fields["total_amount"] = _capture(
        text,
        r"^\s*(?:grand\s+total|invoice\s+total|total\s+due|amount\s+due|total)\s*[:#-]\s*([$€£]?\s*\(?[\d,]+(?:\.\d{1,2})?\)?)\s*$",
    )
    fields["payment_terms"] = _capture(
        text, r"^\s*(?:payment\s+terms|terms)\s*[:#-]\s*(.+?)\s*$"
    )
    return fields


def _parse_decimal(value: str) -> Decimal | None:
    cleaned = re.sub(r"[$€£,\s]", "", value)
    if cleaned.startswith("(") and cleaned.endswith(")"):
        cleaned = f"-{cleaned[1:-1]}"
    try:
        amount = Decimal(cleaned)
    except InvalidOperation:
        return None
    return amount if amount.is_finite() else None


def invoice_total_check(fields: dict[str, str]) -> tuple[Decimal, Decimal] | None:
    """Return expected and stated totals when all line-item amounts are available."""
    quantity = _parse_decimal(fields.get("quantity", ""))
    unit_price = _parse_decimal(fields.get("unit_price", ""))
    tax = _parse_decimal(fields.get("tax", ""))
    total = _parse_decimal(fields.get("total_amount", ""))
    if None in (quantity, unit_price, tax, total):
        return None
    return quantity * unit_price + tax, total


def invoice_total_mismatch(fields: dict[str, str]) -> bool | None:
    amounts = invoice_total_check(fields)
    if amounts is None:
        return None
    expected, stated = amounts
    return abs(expected - stated) > Decimal("0.02")
