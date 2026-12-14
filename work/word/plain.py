from pathlib import Path
from zipfile import ZipFile
from lxml import etree as ET
from docx import Document
import hashlib
wd=Path(__file__).resolve().parent
src=wd/'blackreport.docx'
out=wd/"plain.docx"
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
def fills(root):
    return root.xpath('//w:shd | //w:highlight | //w:background',namespaces=ns)
(wd/'sourcehash.txt').write_text(hashlib.sha256(src.read_bytes()).hexdigest())
with ZipFile(src) as a, ZipFile(out,'w') as b:
    for info in a.infolist():
        data=a.read(info)
        name=info.filename
        if name=='word/document.xml' or name.startswith(('word/header','word/footer')) and name.endswith('.xml'):
            root=ET.fromstring(data)
            for node in fills(root):
                parents=node.xpath('ancestor::w:p[1]',namespaces=ns)
                if parents:print(name, ''.join(parents[0].itertext())[:24])
                node.getparent().remove(node)
            if data!=a.read(info) or name=='word/document.xml':
                data=ET.tostring(root,encoding='UTF-8',xml_declaration=True,standalone=True)
        b.writestr(info,data)
with ZipFile(src) as a, ZipFile(out) as b:
    assert b.testzip() is None
    for name in a.namelist():
        if name!='word/document.xml':
            assert a.read(name)==b.read(name)
        if name=='word/document.xml' or name.startswith(('word/header','word/footer')) and name.endswith('.xml'):
            x,y=[ET.fromstring(z.read(name)) for z in (a,b)]
            assert not fills(y)
            assert list(x.itertext())==list(y.itertext())
            assert set(y.xpath('//w:color/@w:val',namespaces=ns))<={'000000'}
    styles=ET.fromstring(b.read('word/styles.xml'))
    print('Paragraph and character style fills:',len(styles.xpath('//w:style[@w:type="paragraph" or @w:type="character"]//w:shd',namespaces=ns)))
doc=Document(out)
assert len(doc.tables)==4 and len(doc.inline_shapes)==7 and len(doc._element.xpath('.//m:oMath'))==2
print('Verified docx',out.stat().st_size)
