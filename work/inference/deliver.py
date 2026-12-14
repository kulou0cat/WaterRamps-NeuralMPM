from analysis import *
import base64,shutil,zipfile,re
out=base.parents[1]/'outputs'/'WaterRamps_Inference'
out.mkdir(exist_ok=True,parents=True)
html=(base/'report.html').read_text(encoding='utf8')
assert html.count('<img')==2
assert all(base64.b64decode(s).startswith(b'\x89PNG') for s in re.findall(r'base64,([^"]+)"',html))
s=json.loads((root/'main/settings.json').read_text())['sha256']
for name in ('dev','repeat','timing'):
    assert json.loads((root/name/'settings.json').read_text())['sha256']==s
assert s['best.ckpt']==json.loads((root/'training_settings.json').read_text(encoding='utf8'))['ckpts']['G0'][1]
for fi in ('report.html','quality.png','timing.png'):
    shutil.copy2(base/fi,out/fi)
for dr in ('dev','main','repeat','timing'):
    shutil.copy2(root/dr/'means.csv',out/(dr+'_means.csv'))
shutil.copy2(root/'repeat/cell_totals.csv',out)
target=out/'WaterRamps_G4-G6.zip'
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for f in sorted(base.rglob('*')):
        if f.is_file() and f.name!='deliver.py' and f.suffix in ('.py','.md','.csv','.html','.png','.json'):
            z.write(f,f.relative_to(base).as_posix())
with zipfile.ZipFile(target) as z:
    assert z.testzip() is None
    assert sum(f.endswith('_calls.csv') for f in z.namelist())==101
    assert sum(f.endswith('_frames.csv') for f in z.namelist())==101
    print('Passed.',len(z.namelist()),target.stat().st_size)
