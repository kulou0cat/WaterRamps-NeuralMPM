from pathlib import Path
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import RGBColor
from zipfile import ZipFile
from lxml import etree as ET
wd=Path(__file__).resolve().parent
src=wd/'report.docx'
out=wd/'blackreport.docx'
doc=Document(src)
black=RGBColor(0,0,0)
for name in ('Normal','Title','Heading 1','Heading 2','Caption','Header','Footer','Hyperlink','FollowedHyperlink'):
    if name in doc.styles: doc.styles[name].font.color.rgb=black
for root in (doc._element,doc.sections[0].header._element,doc.sections[0].footer._element):
    for c in root.xpath('.//w:color'):
        c.attrib.clear()
        c.set(qn('w:val'),'000000')
for table in doc.tables:
    for shading in table._tbl.xpath('.//w:shd'):
        shading.getparent().remove(shading)
    pr=table._tbl.tblPr
    borders=OxmlElement('w:tblBorders')
    for side in ('top','left','bottom','right','insideH','insideV'):
        rule=OxmlElement('w:'+side)
        for k,v in dict(val='single',sz='4',space='0',color='939393').items():rule.set(qn('w:'+k),v)
        borders.append(rule)
    pr.insert_element_before(borders,'w:tblLayout','w:tblCellMar','w:tblLook')
doc.save(out)
check=Document(out)
assert len(check.tables)==4 and len(check.inline_shapes)==7
assert len(check._element.xpath('.//m:oMath'))==2
cells=check._element.xpath('.//w:tc')
assert len(cells)==113 and not check._element.xpath('.//w:tbl//w:shd')
assert all(r.find(qn('w:rPr')).find(qn('w:color')).get(qn('w:val'))=='000000' for r in check._element.xpath('.//w:tc//w:r[w:t]'))
with ZipFile(src) as a, ZipFile(out) as b:
    for n in ('word/document.xml','word/header1.xml','word/footer1.xml'):
        x,y=[ET.fromstring(z.read(n)) for z in (a,b)]
        assert list(x.itertext())==list(y.itertext())
        assert all(c.get(qn('w:val'))=='000000' for c in y.iter(qn('w:color')))
    assert all(a.read(n)==b.read(n) for n in a.namelist() if n.startswith('word/media/'))
print('4 tables, 113 cells unfilled. All font colors black. Text, formulas and figures preserved.')
