"""Build the research DOCX from Markdown; requires python-docx.

Visual rendering and inspection remain a separate release check.
"""
from pathlib import Path
import re
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from docx.opc.constants import RELATIONSHIP_TYPE as RT

SOURCE = Path(__file__).with_name('TSE技术调研与开发计划_20261111.md')


def inline(p, value):
    for piece in re.split(r'(\[[^\]]+\]\([^\)]+\)|\*\*[^*]+\*\*|`[^`]+`)', value):
        link = re.fullmatch(r'\[([^\]]+)\]\(([^\)]+)\)', piece)
        if link:
            label, url = link.groups()
            h = OxmlElement('w:hyperlink')
            h.set(qn('r:id'), p.part.relate_to(url, RT.HYPERLINK, is_external=True))
            r = OxmlElement('w:r'); props = OxmlElement('w:rPr')
            color = OxmlElement('w:color'); color.set(qn('w:val'), '175A8A')
            props.append(color); r.append(props)
            t = OxmlElement('w:t'); t.text = label; r.append(t); h.append(r); p._p.append(h)
        elif piece.startswith('**'):
            p.add_run(piece[2:-2]).bold = True
        elif piece.startswith('`'):
            p.add_run(piece[1:-1])
        else:
            p.add_run(piece)


def table(doc, source):
    rows = [[c.strip() for c in x.strip().strip('|').split('|')] for x in source]
    align = rows.pop(1); cols = len(rows[0])
    widths = {2:[1.35,5.65],3:[1.25,2.85,2.9],4:[1.3,1.9,1.9,1.9],
              6:[1.25,1.5,1.05,1.05,1.05,1.1]}.get(cols,[7/cols]*cols)
    if rows[0][0] == '执行方式': widths = [1.55,.65,.85,1.05,1.5,1.4]
    t = doc.add_table(rows=1, cols=cols); t.autofit = False
    for c,w in zip(t.columns,widths): c.width=Inches(w)
    borders=OxmlElement('w:tblBorders')
    for edge in ('top','left','bottom','right','insideH','insideV'):
        e=OxmlElement('w:'+edge)
        for k,v in [('val','single'),('sz','4'),('color','D9D9D9')]: e.set(qn('w:'+k),v)
        borders.append(e)
    t._tbl.tblPr.append(borders)
    margins=OxmlElement('w:tblCellMar')
    for edge in ('top','left','bottom','right'):
        e=OxmlElement('w:'+edge); e.set(qn('w:w'),'90'); e.set(qn('w:type'),'dxa'); margins.append(e)
    t._tbl.tblPr.append(margins)
    for i,values in enumerate(rows):
        row=t.rows[0] if i==0 else t.add_row()
        trpr=row._tr.get_or_add_trPr(); trpr.append(OxmlElement('w:cantSplit'))
        if i==0: trpr.append(OxmlElement('w:tblHeader'))
        for j,(cell,value) in enumerate(zip(row.cells,values)):
            cell.width=Inches(widths[j]); cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p=cell.paragraphs[0]; p.paragraph_format.space_after=Pt(1); p.paragraph_format.line_spacing=1.12
            if i==0 or (j>0 and ':' in align[j]): p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            inline(p,value)
            for r in p.runs: r.font.size=Pt(10); r.bold=i==0
            if i==0:
                shade=OxmlElement('w:shd'); shade.set(qn('w:fill'),'DCEAF4'); cell._tc.get_or_add_tcPr().append(shade)
    doc.add_paragraph().paragraph_format.space_after=Pt(2)


def build():
    doc=Document(); sec=doc.sections[0]
    sec.page_width=Inches(8.5); sec.page_height=Inches(11)
    sec.top_margin=sec.bottom_margin=Inches(.7)
    sec.left_margin=sec.right_margin=Inches(.75)
    sec.header_distance=sec.footer_distance=Inches(.3)
    for name in ('Normal','Title','Subtitle','Heading 1','Heading 2','Heading 3'):
        s=doc.styles[name]; s.font.name='Calibri'; s.font.size=Pt(11); s.font.color.rgb=RGBColor(0,0,0)
        s._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Microsoft YaHei')
        s.paragraph_format.space_after=Pt(7); s.paragraph_format.line_spacing=1.25
    for name,size in [('Title',24),('Heading 1',16),('Heading 2',12.5),('Heading 3',11.5)]:
        s=doc.styles[name]; s.font.size=Pt(size); s.font.bold=True
        s.paragraph_format.space_before=Pt(12); s.paragraph_format.keep_with_next=True
    sec.header.paragraphs[0].add_run('TSE 技术调研与开发计划').font.size=Pt(9)
    p=sec.footer.paragraphs[0]; p.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    p.add_run('2026 年 11 月 11 日    ').font.size=Pt(9)
    field=OxmlElement('w:fldSimple'); field.set(qn('w:instr'),'PAGE'); p._p.append(field)
    lines=SOURCE.read_text(encoding='utf8').splitlines(); i=0
    while i<len(lines):
        line=lines[i]
        if not line.strip(): i+=1; continue
        if line.startswith('|'):
            rows=[]
            while i<len(lines) and lines[i].startswith('|'): rows.append(lines[i]); i+=1
            table(doc,rows); continue
        if line.startswith('#'):
            level=len(line)-len(line.lstrip('#')); title=re.sub(r'(?<=\d)\.(?=\d)',' ',line[level:].strip())
            p=doc.add_paragraph(style='Title' if level==1 else f'Heading {level-1}'); p.add_run(title)
            if title.startswith('9 来源'): p.paragraph_format.page_break_before=True
        elif line.startswith('- '):
            p=doc.add_paragraph(); p.paragraph_format.left_indent=Inches(.2); p.paragraph_format.first_line_indent=Inches(-.2)
            inline(p,line[2:])
            for r in p.runs: r.font.size=Pt(10)
        else:
            p=doc.add_paragraph(); inline(p,line)
        i+=1
    doc.core_properties.title='TSE 技术调研与开发计划'
    doc.core_properties.subject='单麦 CPU 8 ms 流式目标说话人提取的研究综述与两人开发计划'
    doc.core_properties.author='TSE 项目'
    # The bundled default template can contain a decorative title rule.
    for root in (doc.styles.element, doc.element):
        for border in list(root.iter(qn('w:pBdr'))):
            border.getparent().remove(border)
    output=SOURCE.with_suffix('.docx'); doc.save(output); print(output)


if __name__=='__main__': build()
