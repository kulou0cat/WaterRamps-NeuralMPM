from pathlib import Path
import re
from docx import Document
from docx.shared import Mm,Pt,RGBColor
from docx.enum.text import WD_TAB_ALIGNMENT
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from lxml import html
H=Path(__file__).parent
src=html.fromstring((H.parent/'paper/report.html').read_text(encoding='utf8'))
d=Document()
navy='153951';teal='00786F';ink='203445';muted='455F70'
s=d.sections[0]
s.page_width=Mm(210);s.page_height=Mm(297)
s.left_margin=s.right_margin=Mm(17)
s.top_margin=s.bottom_margin=Mm(19)
s.header_distance=s.footer_distance=Mm(9.5)
for e in s._sectPr.xpath('./w:docGrid'):e.getparent().remove(e)
def el(tag,**kw):
 a=OxmlElement(tag)
 for k,v in kw.items():a.set(qn('w:'+k),str(v))
 return a
def fmt(obj,size,color,bold=False,italic=False):
 f=obj.font;f.name='Arial';f.size=Pt(size);f.color.rgb=RGBColor.from_string(color);f.bold=bold;f.italic=italic
 r=obj._element.get_or_add_rPr().rFonts
 for k in list(r.attrib):
  if 'theme' in k.lower():del r.attrib[k]
 r.set(qn('w:eastAsia'),'Microsoft YaHei')
 obj._element.get_or_add_rPr().append(el('w:lang',val='en-US',eastAsia='zh-CN'))
def add(p,t,size=10.5,color=ink,b=False,it=False):
 r=p.add_run(t);fmt(r,size,color,b,it);return r
for style,size,col in [('Normal',10.5,ink),('Title',20,navy),('Heading 1',18,navy),('Heading 2',12.5,teal),('Caption',9,muted),('Header',9,muted),('Footer',9,muted)]:
 st=d.styles[style];fmt(st,size,col,style in ('Title','Heading 1','Heading 2'))
 for e in st.element.xpath('./w:pPr/w:pBdr|./w:rPr/w:spacing|./w:pPr/w:tabs'):e.getparent().remove(e)
d.core_properties.title=src.xpath('//h1')[0].text_content()
d.core_properties.author='WaterRamps'
d.core_properties.subject='深度学习课程设计 2026'
d.core_properties.comments=''
def para(line=17,bef=0,aft=4,style='Normal',p=None,align=0):
 if p is None:p=d.add_paragraph(style=style)
 p.alignment=align
 a=p.paragraph_format;a.space_before=Pt(bef);a.space_after=Pt(aft);a.line_spacing=Pt(line) if line else 1.0;a.widow_control=False
 pr=p._p.get_or_add_pPr()
 for z in ['autoSpaceDE','autoSpaceDN','snapToGrid']:pr.append(el('w:'+z,val=0))
 return p
def field(p,code,result,size,col,bold=False):
 p.add_run()._r.append(el('w:fldChar',fldCharType='begin'))
 x=el('w:instrText');x.set(qn('xml:space'),'preserve');x.text=' '+code+' ';p.add_run()._r.append(x)
 p.add_run()._r.append(el('w:fldChar',fldCharType='separate'));add(p,result,size,col,bold)
 p.add_run()._r.append(el('w:fldChar',fldCharType='end'))
for top,part in [(True,s.header),(False,s.footer)]:
 p=para(14,0,0,p=part.paragraphs[0]);p.paragraph_format.tab_stops.add_tab_stop(Mm(175.5),WD_TAB_ALIGNMENT.RIGHT)
 br=el('w:pBdr');br.append(el('w:bottom' if top else 'w:top',val='single',sz=6,space=4,color='B5CBCF'));p._p.get_or_add_pPr().append(br)
 if top:
  add(p,'深度学习课程设计　/　2026 秋季',9,navy,True);add(p,'\tNeuralMPM   /   WaterRamps',9,teal,True)
 else:
  add(p,'WaterRamps\t',9,muted);field(p,'PAGE','1',9,teal,True)
def bodyrun(p,t,z,col,it):
 for part in re.split(r'(?<=[，。！？、])',t):
  if part:add(p,part,z,col,False,it)
def rich(p,e,z,col=ink,italic=False):
 if e.text:bodyrun(p,e.text,z,col,italic)
 for x in e:
  t=x.text_content()
  if x.tag=='a':
   h=el('w:hyperlink');h.set(qn('r:id'),p.part.relate_to(x.get('href'),RT.HYPERLINK,is_external=True))
   r=add(p,t,z,'006678');r.underline=True;h.append(r._r);p._p.append(h)
  elif x.tag in ['sub','sup']:
   r=add(p,t,z,col,False,italic);setattr(r.font,{'sup':'superscript','sub':'subscript'}[x.tag],True)
  elif x.tag in ['strong','b']:
   if t.startswith(('图 ','表 ')):
    add(p,t[0]+' ',z,teal,True);field(p,'SEQ '+('Figure' if t[0]=='图' else 'Table')+' \\* ARABIC',t[2:],z,teal,True);add(p,'　',z,col)
   else:add(p,t,z,navy,True)
  else:rich(p,x,z,col,x.tag=='i')
  if x.tail:bodyrun(p,x.tail,z,col,italic)
def eq(e):
 p=para(25,1,4,align=1);m=el('m:oMath');p._p.append(m)
 def mr(t):
  r=el('m:r');rp=el('m:rPr');sty=el('m:sty');sty.set(qn('m:val'),'p' if t in ['area','max','det'] else 'i');rp.append(sty);r.append(rp)
  f=el('w:rPr');f.append(el('w:rFonts',ascii='Cambria Math',hAnsi='Cambria Math'));f.append(el('w:color',val=navy));f.append(el('w:sz',val=24));r.append(f)
  a=el('m:t');a.set(qn('xml:space'),'preserve');a.text=t;r.append(a);return r
 def sc(base,sub,sup=False):
  a=el('m:sSup' if sup else 'm:sSub');b=el('m:e');b.append(mr(base));a.append(b);b=el('m:sup' if sup else 'm:sub');b.append(mr(sub));a.append(b);return a
 items=[sc('e','i'),' = |','det','(I + ∇',sc('d','i'),') − 1|　　 ',sc('L','area'),' = (1/N) ',sc('∑','i∈Ω'),' ','max','(',sc('e','i'),' − ε, 0',sc(')','2',True)] if e.text.startswith('e') else [sc('d','∗',True),' = d − α ',sc('h','2',True),' N ',sc('∇','d'),' ',sc('L','area'),'　　 h = 0.84 / 64']
 for a in items:m.append(mr(a) if isinstance(a,str) else a)
def table(e,num):
 rows=e.xpath('.//tr')
 widths=[[41,30,105],[24,26,29,18,26,23,30],[24,26,29,18,26,23,30],[14,21,25,22,22,25,47]][num-1]
 t=d.add_table(rows=len(rows),cols=len(widths));t.autofit=False
 for c,w in zip(t.columns,widths):c.width=Mm(w)
 mar=el('w:tblCellMar')
 for edge,n in [('top',50),('bottom',50),('left',80),('right',80)]:mar.append(el('w:'+edge,w=n,type='dxa'))
 t._tbl.tblPr.append(mar)
 for i,tr in enumerate(rows):
  row=t.rows[i];pr=row._tr.get_or_add_trPr();pr.append(el('w:cantSplit'))
  if not i:pr.append(el('w:tblHeader'))
  for j,(c,a) in enumerate(zip(row.cells,tr)):
   c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER;c.width=Mm(widths[j])
   c._tc.get_or_add_tcPr().append(el('w:shd',fill=navy if not i else ('F1F6F8' if i%2 else 'FAFBFC')))
   p=para(15 if num==1 else 14,0,0,p=c.paragraphs[0],align=0 if j==0 or num==1 else 2)
   p.paragraph_format.keep_with_next=i==0
   best=bool(a.xpath('b'));color='FFFFFF' if not i else (teal if best else ink)
   if a.xpath('span/@style'):color=a.xpath('span/@style')[0][-6:]
   add(p,a.text_content(),9.5 if num==1 else (9 if i else 8.5),color,not i or not j or best)
fig=nt=0
for page,main in enumerate(src.xpath('//main'),1):
 line=[18,16.5,18,17.5,17.5,18][page-1]
 for e in main:
  typ=e.get('class','');tag=e.tag
  if tag=='h1':add(para(33,1,4,'Title'),e.text_content(),20,navy,True)
  elif tag=='h2':
   p=para(30,0,7,'Heading 1');p.paragraph_format.page_break_before=True
   add(p,e[0].text+'　',17,teal,True);add(p,e[0].tail,18,navy,True)
  elif tag=='h3':add(para(21,5,3,'Heading 2'),e.text_content(),12.5,teal,True)
  elif tag=='figure':
   fig+=1;p=para(None,3,2,align=1);p.paragraph_format.keep_with_next=True
   pic=p.add_run().add_picture(str(H/f'fig{fig}.png'),width=Mm([175,169,175,168,173,172,175][fig-1]))
   cap=e.xpath('.//figcaption')[0];pic._inline.docPr.set('descr',cap.text_content());rich(para(14,1,6,'Caption'),cap,9,muted)
  elif tag=='table':nt+=1;table(e,nt)
  elif typ=='tag':add(para(14,0,1),e.text_content(),9,teal,True)
  elif typ=='meta':add(para(17,0,2),'　　　'.join(c.text_content() for c in e),10.5,navy,True)
  elif typ=='url':rich(para(15,0,8),e,9,muted)
  elif typ=='eq':eq(e)
  elif typ=='cap':
   p=para(14,4,4,'Caption');p.paragraph_format.keep_with_next=tag=='div';rich(p,e,9,muted)
  elif typ in ('abstract','notice','note'):
   p=para(17 if typ=='abstract' else 15,5,6);p._p.get_or_add_pPr().append(el('w:shd',fill='EAF6F4'));p.paragraph_format.left_indent=Mm(2);p.paragraph_format.right_indent=Mm(2)
   rich(p,e,10.5 if typ=='abstract' else 9.5)
  elif typ=='ref':rich(para(13,0,2),e,9,muted)
  else:rich(para(line,5 if e.getprevious().tag=='table' else 0,5),e,11 if page in (1,3,6) else 10.5)
d.save(H/'report.docx')
print('tables',nt,'figures',fig)
