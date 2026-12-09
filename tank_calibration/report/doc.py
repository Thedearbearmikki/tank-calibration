"""
A small document model for the GOST forms and its renderers: xlsx
(openpyxl), docx (python-docx) and pdf (the docx converted by
LibreOffice). The builders in ``gost8996`` fill the model; the forms
keep the table numbers, column headings and column numbering of the
standard.

Numbers are kept as numbers with a number of decimals: xlsx gets real
numeric cells, docx and pdf get text with a decimal comma.

Author: tank-calibration project
"""

import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Union


@dataclass
class Cell:
    value: Union[str, float, int, None] = ""
    colspan: int = 1
    rowspan: int = 1
    decimals: Optional[int] = None
    bold: bool = False
    align: str = "center"          # left | center | right

    def text(self) -> str:
        v = self.value
        if v is None or v == "":
            return ""
        if isinstance(v, str):
            return v
        if self.decimals is None:
            s = f"{v:g}" if isinstance(v, float) else str(v)
        else:
            s = f"{v:.{self.decimals}f}"
            if s.startswith("-") and float(s) == 0:
                s = s[1:]
        return s.replace(".", ",").replace("-", "−")


CellLike = Union[Cell, str, float, int, None]


def C(v, d: Optional[int] = None, **kw) -> Cell:
    return Cell(v, decimals=d, **kw)


def _cell(c: CellLike) -> Cell:
    return c if isinstance(c, Cell) else Cell(c)


@dataclass
class Table:
    caption: str
    header: List[List[CellLike]]
    rows: List[List[CellLike]]
    unit: str = ""                       # "В миллиметрах" at the right of the caption
    numbering: bool = True               # row of column numbers 1, 2, ...
    notes: List[str] = field(default_factory=list)
    widths: Optional[List[float]] = None  # relative column widths


@dataclass
class Para:
    text: str
    bold: bool = False
    align: str = "left"
    size: float = 11


@dataclass
class Signature:
    lead: str = ""
    labels: Sequence[str] = ("должность", "личная подпись", "инициалы, фамилия")
    values: Sequence[str] = ("", "", "")


@dataclass
class PageBreak:
    pass


Block = Union[Table, Para, Signature, PageBreak]


@dataclass
class Document:
    title: str                           # sheet name / file title
    blocks: List[Block] = field(default_factory=list)
    landscape: bool = False

    def add(self, *b: Block) -> "Document":
        self.blocks.extend(b)
        return self


# =========================
# Grid of a table (spans)
# =========================

def _grid(rows: List[List[CellLike]]):
    """Place cells with spans: [(r, c, cell)], number of columns."""
    occupied = set()
    placed = []
    ncol = 0
    for r, row in enumerate(rows):
        c = 0
        for item in row:
            cell = _cell(item)
            while (r, c) in occupied:
                c += 1
            placed.append((r, c, cell))
            for dr in range(cell.rowspan):
                for dc in range(cell.colspan):
                    occupied.add((r + dr, c + dc))
            c += cell.colspan
            ncol = max(ncol, c)
    return placed, ncol


def _all_rows(t: Table):
    head, ncol_h = _grid(t.header)
    nh = len(t.header)
    body = list(t.rows)
    numbering = [[str(i + 1) for i in range(ncol_h)]] if t.numbering and ncol_h else []
    rows = t.header + numbering + body
    placed, ncol = _grid(rows)
    return placed, max(ncol, ncol_h), nh + len(numbering), len(rows)


# =========================
# xlsx
# =========================

def write_xlsx(docs: List[Document], path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, Side
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    wb.remove(wb.active)
    thin = Side(style="thin")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    for d in docs:
        ws = wb.create_sheet(d.title[:31])
        r0 = 1
        widest = 1
        for b in d.blocks:
            if isinstance(b, Para):
                ws.cell(r0, 1, b.text).font = Font(bold=b.bold, size=b.size)
                r0 += 1
            elif isinstance(b, Signature):
                if b.lead:
                    ws.cell(r0, 1, b.lead)
                    r0 += 1
                for i, (lab, val) in enumerate(zip(b.labels, b.values)):
                    ws.cell(r0, 1 + 2 * i, val or "____________")
                    ws.cell(r0 + 1, 1 + 2 * i, lab).font = Font(size=8, italic=True)
                r0 += 3
            elif isinstance(b, PageBreak):
                r0 += 1
            elif isinstance(b, Table):
                cap = ws.cell(r0, 1, b.caption)
                cap.font = Font(bold=True)
                placed, ncol, nhead, nrows = _all_rows(b)
                if b.unit:
                    ws.cell(r0, ncol, b.unit).alignment = Alignment(horizontal="right")
                r0 += 1
                widest = max(widest, ncol)
                for r, c, cell in placed:
                    x = ws.cell(r0 + r, 1 + c)
                    v = cell.value
                    x.value = v if v != "" else None
                    if isinstance(v, (int, float)) and cell.decimals is not None:
                        x.number_format = "0" if cell.decimals == 0 else "0." + "0" * cell.decimals
                    x.alignment = Alignment(horizontal=cell.align, vertical="center", wrap_text=True)
                    if r < nhead or cell.bold:
                        x.font = Font(bold=r < len(b.header) or cell.bold, size=9 if r < nhead else 11)
                    if cell.colspan > 1 or cell.rowspan > 1:
                        ws.merge_cells(start_row=r0 + r, start_column=1 + c,
                                       end_row=r0 + r + cell.rowspan - 1,
                                       end_column=c + cell.colspan)
                for rr in range(nrows):
                    for cc in range(ncol):
                        ws.cell(r0 + rr, 1 + cc).border = border
                r0 += nrows
                for n in b.notes:
                    ws.cell(r0, 1, n).font = Font(size=9, italic=True)
                    r0 += 1
                r0 += 1
        for cc in range(1, widest + 1):
            ws.column_dimensions[get_column_letter(cc)].width = 14
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


# =========================
# docx
# =========================

def write_docx(docs: List[Document], path) -> None:
    from docx import Document as Docx
    from docx.enum.section import WD_ORIENT
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
    from docx.shared import Cm, Pt

    align = {"left": WD_ALIGN_PARAGRAPH.LEFT, "center": WD_ALIGN_PARAGRAPH.CENTER,
             "right": WD_ALIGN_PARAGRAPH.RIGHT}
    out = Docx()
    st = out.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(11)
    first = True
    for d in docs:
        if first:
            sec = out.sections[0]
            first = False
        else:
            from docx.enum.section import WD_SECTION
            sec = out.add_section(WD_SECTION.NEW_PAGE)
        if d.landscape:
            sec.orientation = WD_ORIENT.LANDSCAPE
            sec.page_width, sec.page_height = Cm(29.7), Cm(21.0)
        else:
            sec.orientation = WD_ORIENT.PORTRAIT
            sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
        for m in ("left_margin", "right_margin"):
            setattr(sec, m, Cm(1.5))
        sec.top_margin = sec.bottom_margin = Cm(1.5)

        for b in d.blocks:
            if isinstance(b, Para):
                p = out.add_paragraph()
                p.alignment = align[b.align]
                run = p.add_run(b.text)
                run.bold = b.bold
                run.font.size = Pt(b.size)
            elif isinstance(b, PageBreak):
                out.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
            elif isinstance(b, Signature):
                if b.lead:
                    out.add_paragraph(b.lead)
                t = out.add_table(rows=2, cols=len(b.labels))
                for i, (lab, val) in enumerate(zip(b.labels, b.values)):
                    c = t.cell(0, i)
                    c.text = val or "_______________"
                    c2 = t.cell(1, i)
                    c2.text = lab
                    for par in c2.paragraphs:
                        for r in par.runs:
                            r.font.size = Pt(8)
                            r.italic = True
            elif isinstance(b, Table):
                p = out.add_paragraph()
                r = p.add_run(b.caption)
                r.bold = True
                if b.unit:
                    p.add_run("\t" + b.unit)
                placed, ncol, nhead, nrows = _all_rows(b)
                t = out.add_table(rows=nrows, cols=ncol)
                t.style = "Table Grid"
                t.alignment = WD_TABLE_ALIGNMENT.CENTER
                # merges first (few, in headers), then one pass over cached cells:
                # t.cell() is linear in the table size
                for rr, cc, cell in placed:
                    if cell.colspan > 1 or cell.rowspan > 1:
                        t.cell(rr, cc).merge(t.cell(rr + cell.rowspan - 1, cc + cell.colspan - 1))
                grid = [row.cells for row in t.rows]
                for rr, cc, cell in placed:
                    target = grid[rr][cc]
                    target.text = cell.text()
                    for par in target.paragraphs:
                        par.alignment = align[cell.align]
                        for run in par.runs:
                            run.font.size = Pt(8 if rr < nhead else 9)
                            run.bold = cell.bold or rr < len(b.header)
                for n in b.notes:
                    q = out.add_paragraph()
                    run = q.add_run(n)
                    run.font.size = Pt(9)
                    run.italic = True
                out.add_paragraph()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.save(path)


def write_pdf(docs: List[Document], path) -> bool:
    """PDF through LibreOffice; returns False when it is not installed."""
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        return False
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / (path.stem + ".docx")
        write_docx(docs, src)
        subprocess.run(
            [soffice, "--headless", "--convert-to", "pdf", "--outdir", tmp, str(src)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180,
        )
        shutil.move(str(Path(tmp) / (path.stem + ".pdf")), path)
    return True
