from pathlib import Path
import shutil,zipfile,csv,json,re,base64
root=Path(__file__).parent.resolve()
dst=root.parents[1]/'outputs'/'WaterRamps_Ab﻿lation'.replace('\ufeff','')
dst.mkdir(exist_ok=True)
for f in ['ablation.html','by_scene.png','curves.png','example.png','main/means.csv','main/scenes.csv','main/paired.csv']:
    shutil.copy2(root/f,dst)
html=(dst/'ablation.html').read_text(encoding='utf8')
assert html.count('<table>')==6 and html.count('<img ')==3
assert all(base64.b64decode(s).startswith(b'\x89PNG') for s in re.findall(r'base64,([^"]+)"',html))
for name in ['prior','repeat','main']:
    sub=root/name
    assert json.loads((sub/'settings.json').read_text(encoding='utf8'))['ckpts']==json.loads((root/'main/settings.json').read_text(encoding='utf8'))['ckpts']
    assert len(list(csv.DictReader((sub/'scenes.csv').open())))==40
    assert len(list(sub.glob('*_calls.csv')))==40
with zipfile.ZipFile(dst/'WaterRamps_G0-G3.zip','w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for f in sorted(root.rglob('*')):
        if f.is_file() and f.name!='package.py' and f.suffix in ['.py','.png','.csv','.html','.json','.md']:
            z.write(f,f.relative_to(root).as_posix())
with zipfile.ZipFile(dst/'WaterRamps_G0-G3.zip') as z:
    assert z.testzip() is None
    print(dst,len(z.namelist()))
print('Passed')
