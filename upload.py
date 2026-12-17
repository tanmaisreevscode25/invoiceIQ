from __future__ import annotations

import hashlib
import sqlite3

import pandas as pd
import streamlit as st

from invoiceIQ.extraction import (
    FIELD_LABELS,
    InvoiceExtractionError,
    extract_invoice_fields,
    extract_invoice_text,
    invoice_total_check,
    invoice_total_mismatch,
)
from invoiceIQ.storage import load_invoice_history, save_invoice


def _clear_draft() -> None:
    for key in (
        "invoice_draft",
        "invoice_draft_hash",
        "invoice_draft_filename",
        "invoice_draft_text",
        "invoice_draft_method",
    ):
        st.session_state.pop(key, None)


def _render_draft() -> None:
    fields = st.session_state["invoice_draft"]
    revision = st.session_state["invoice_draft_revision"]
    data = pd.DataFrame(
        [
            {
                "Field": label,
                "Value": fields.get(key, ""),
                "Review": "Missing" if not fields.get(key, "").strip() else "Ready",
            }
            for key, label in FIELD_LABELS.items()
        ]
    )
    edited = st.data_editor(
        data,
        key=f"invoice_fields_editor_{revision}",
        disabled=["Field", "Review"],
        column_config={
            "Field": st.column_config.TextColumn("Invoice field"),
            "Value": st.column_config.TextColumn("Extracted value"),
            "Review": st.column_config.TextColumn("Status"),
        },
        hide_index=True,
        num_rows="fixed",
        alt="Extracted invoice fields for review and editing",
    )
    current_fields = {
        key: str(edited.loc[edited["Field"] == label, "Value"].iloc[0] or "").strip()
        for key, label in FIELD_LABELS.items()
    }

    missing = [label for key, label in FIELD_LABELS.items() if not current_fields[key]]
    if missing:
        st.warning("Missing information — review or fill in: " + ", ".join(missing))

    mismatch = invoice_total_mismatch(current_fields)
    amounts = invoice_total_check(current_fields)
    if mismatch:
        expected, stated = amounts
        st.error(
            f"Total does not reconcile: quantity × unit price + tax is "
            f"{expected:.2f}, but the invoice total is {stated:.2f}."
        )
    elif mismatch is False:
        st.success("The line-item amount and tax reconcile with the invoice total.")
    else:
        st.info("Enter quantity, unit price, tax, and total amount to check the invoice total.")

    reviewed = st.checkbox(
        "I have reviewed and verified these invoice details.",
        key=f"invoice_reviewed_{revision}",
    )
    required_fields = ("vendor_name", "invoice_number", "total_amount")
    missing_required = [FIELD_LABELS[key] for key in required_fields if not current_fields[key]]
    can_save = reviewed and not missing_required and mismatch is not True
    if missing_required:
        st.caption("Before saving, provide: " + ", ".join(missing_required) + ".")

    if st.button(
        "Save verified invoice",
        key=f"save_invoice_{revision}",
        type="primary",
        disabled=not can_save,
    ):
        try:
            invoice_id = save_invoice(st.session_state["invoice_draft_filename"], current_fields)
        except sqlite3.Error as exc:
            st.error(f"Invoice could not be saved to SQLite: {exc}")
        else:
            st.session_state["invoice_saved_hash"] = st.session_state["invoice_draft_hash"]
            st.session_state["invoice_saved_message"] = (
                f"Invoice {current_fields['invoice_number']} saved to history (record {invoice_id})."
            )
            _clear_draft()
            st.rerun()

    with st.expander("Review extracted source text"):
        st.caption(f"Method: {st.session_state['invoice_draft_method']}")
        st.text(st.session_state["invoice_draft_text"])


def _render_history() -> None:
    st.markdown(
        '<div class="section-heading"><div class="section-title">Uploaded invoice history</div>'
        '<div class="section-note">Verified invoices saved to this workspace</div></div>',
        unsafe_allow_html=True,
    )
    try:
        history = load_invoice_history()
    except sqlite3.Error as exc:
        st.error(f"Invoice history could not be loaded from SQLite: {exc}")
        return

    if not history:
        st.info("No verified invoices have been saved yet.")
        return

    table = pd.DataFrame(history).rename(
        columns={
            "filename": "File",
            "vendor_name": "Vendor",
            "invoice_number": "Invoice number",
            "invoice_date": "Invoice date",
            "total_amount": "Total amount",
            "saved_at": "Saved at",
        }
    )
    table = table.drop(columns=["id"])
    st.dataframe(
        table,
        hide_index=True,
        column_config={"Total amount": st.column_config.TextColumn("Total amount")},
        alt="History of verified invoices uploaded to InvoiceIQ",
    )


def render_upload_module() -> None:
    st.markdown(
        '<div class="section-heading"><div class="section-title">Smart invoice upload</div>'
        '<div class="section-note">Extract, verify, and save invoice details</div></div>',
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        uploaded_file = st.file_uploader(
            "Upload an invoice (PDF, PNG, JPG, or JPEG)",
            type=["pdf", "png", "jpg", "jpeg"],
            max_upload_size=20,
            key="invoice_file",
        )
        if uploaded_file is None:
            _clear_draft()
            st.caption("Text PDFs are read directly. Scanned PDFs and images are processed with local OCR.")
        else:
            file_bytes = uploaded_file.getvalue()
            file_hash = hashlib.sha256(file_bytes).hexdigest()
            if st.session_state.get("invoice_selected_hash") != file_hash:
                _clear_draft()
                st.session_state.pop("invoice_saved_message", None)
                st.session_state["invoice_selected_hash"] = file_hash
            already_saved = st.session_state.get("invoice_saved_hash") == file_hash
            if already_saved:
                st.success(st.session_state.get("invoice_saved_message", "This invoice is already saved."))
                st.caption("Select a different file to start another invoice.")
            if st.button(
                "Extract invoice details",
                key="extract_invoice_details",
                type="primary",
                disabled=already_saved,
            ):
                progress = st.progress(0, text="Preparing invoice extraction")

                def update_progress(value: float, message: str) -> None:
                    progress.progress(value, text=message)

                try:
                    text, method = extract_invoice_text(file_bytes, uploaded_file.name, update_progress)
                except InvoiceExtractionError as exc:
                    progress.empty()
                    st.error(str(exc))
                else:
                    progress.progress(1.0, text="Extraction complete")
                    st.session_state["invoice_draft"] = extract_invoice_fields(text)
                    st.session_state["invoice_draft_hash"] = file_hash
                    st.session_state["invoice_draft_filename"] = uploaded_file.name
                    st.session_state["invoice_draft_text"] = text
                    st.session_state["invoice_draft_method"] = method
                    st.session_state["invoice_draft_revision"] = (
                        st.session_state.get("invoice_draft_revision", 0) + 1
                    )
                    st.success(f"Invoice text extracted successfully using {method}.")

    if st.session_state.get("invoice_draft"):
        _render_draft()
    _render_history()
