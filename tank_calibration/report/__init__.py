"""Calibration documents by the GOST forms (xlsx, docx, pdf)."""

from typing import Dict

from .doc import Document, write_docx, write_pdf, write_xlsx
from .gost8996 import Calculation
from .gost8996 import all_documents as documents_8996
from .gost8570 import all_documents as documents_8570
from .viewer import write_viewer_json


def all_documents(c: Calculation) -> Dict[str, Document]:
    """Documents by the standard chosen in ``tank.standard`` (8.996 or 8.570)."""
    if c.params.tank.standard == "8.570":
        return documents_8570(c)
    return documents_8996(c)


__all__ = ["Calculation", "Document", "all_documents", "documents_8570", "documents_8996",
           "write_docx", "write_pdf", "write_viewer_json", "write_xlsx"]
