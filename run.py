"""Portable entry point. Historical outputs are read-only. New runs go to runs/."""
from pathlib import Path
import os, sys, subprocess, argparse, shutil, csv, json, hashlib, math
R=Path(__file__).resolve().parent
os.environ['WATER_PROJECT']=str(R)
D=Path(os.environ.get('WATER_DATA',R/'data/WaterRamps')).resolve()
os.environ['WATER_DATA']=str(D)
if 'WATER_WEIGHTS' in os.environ:os.environ['WATER_WEIGHTS']=str(Path(os.environ['WATER_WEIGHTS']).resolve())
A=R/'work/ablation'
I=R/'work/inference'
def execute(script,*args,preview=False):
    line=[sys.executable,'-B','-u',str(script),*map(str,args)]
    print(subprocess.list2cmdline(line),flush=True)
    if not preview:subprocess.run(line,cwd=R,check=True)
def check(value,name):
    if not value:raise ValueError(name)
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def verify(deep=False):
    info=json.loads((A/'main/settings.json').read_text(encoding='utf8'))
    for g,(f,h) in info['ckpts'].items():check(sha(R/f)==h,g)
    for name,h in info['source'].items():check(sha(R/'core'/name)==h,name)
    for src in (A/'main',A/'prior',A/'repeat',I/'results/main',I/'results/repeat'):
        rows=read(src/'scenes.csv')
        check(len(rows)==40 and len({(z["scene"],z["group"]) for z in rows})==40,str(src))
        for rec in read(src/'means.csv'):
            g=rec['group']; rs=[r for r in rows if r['group']==g]
            check(len(rs)==10,g)
            for key in ('pos_mse','vel_rmse','area_pct','iou','chamfer','hinge_post'):
                check(math.isclose(sum(float(r[key]) for r in rs)/10,float(rec[key]),rel_tol=1e-6,abs_tol=1e-11),key)
        for row in rows:
            for kind,n in [('calls',75),('frames',598)]:
                p=src/f"{row['group']}_{row['scene']}_{kind}.csv"
                with p.open() as f:check(sum(1 for x in f if x.strip())==n+1,p)
        print(src.relative_to(R),'OK')
    if deep:
        entries=(R/'SHA256SUMS').read_text(encoding='utf8').splitlines()
        for rec in entries:
            h,f=rec.split('  ',1);check(sha(R/f)==h,f)
        print(len(entries),'SHA-256 checks passed')
    print('Weights, source, five evaluation sets and means verified.')
def prepare(out,folder):
    out.mkdir(parents=True,exist_ok=False)
    for f in folder.glob('*.py'):shutil.copyfile(f,out/f.name)
def train(args):
    if not 1<=args.epochs<=750:raise ValueError('epochs must be in [1,750]')
    out=R/'runs/train'/args.group
    if not args.preview:
        if args.resume:check((out/'training_state.pt').is_file(),'no local state')
        else:check(not out.exists(),f'Choose --resume for {out}')
        check((D/'train').exists() and (D/'valid').exists(),D)
    ld,la={'G0':(0,0),'G1':(14.822242,0),'G2':(14.822242,2436.2994),'G3':(0,2436.2994)}[args.group]
    cmd=['--train',D/'train','--valid',D/'valid','--output',out,'--epochs',args.epochs,
         '--lambda-disp',ld,'--lambda-area',la]+(
        '--schedule-epochs 750 --grid-size 64 --steps-per-call 8 --autoregressive-steps 4 '
        '--width 64 --depth 4 --batch-size 128 --micro-batch-size 32 --sims-in-memory 16 '
        '--passes-over-buffer 20 --area-epsilon 0.016 --lr 0.001 --min-lr 0.00001 '
        '--use-schedulers --save-training-state --val-steps 0 --log-every 10').split()
    if args.resume:cmd.append('--resume')
    execute(R/'core/train.py',*cmd,preview=args.preview)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    sub.add_parser('verify').add_argument('--all',action='store_true')
    t=sub.add_parser('train')
    t.add_argument('group',choices=['G0','G1','G2','G3'])
    t.add_argument('--epochs',type=int,default=26)
    t.add_argument('--resume',action='store_true')
    t.add_argument('--preview',action='store_true')
    for name in ['smoke','ablation','inference','stats']:
        c=sub.add_parser(name)
        c.add_argument('--name',default=name)
        if name in ['smoke','ablation']:c.add_argument('--device',choices=['cpu','cuda'],default='cpu' if name=='smoke' else 'cuda')
    a=p.parse_args()
    if a.action=='verify':return verify(a.all)
    if a.action=='train':return train(a)
    if not a.name or a.name in ['.','..'] or any(x in a.name for x in '/\\:'):p.error('Use a new folder name')
    out=R/'runs'/a.name
    check(not out.exists(),f'{out} exists. Pass a fresh --name.')
    if a.action!='stats':
        ids={'smoke':[80],'ablation':range(70,90),'inference':[60,61,62,*range(80,90)]}[a.action]
        for i in ids:
            f=D/f'valid/sim_{i}.h5';check(f.exists(),f)
    if a.action=='smoke':
        return execute(R/'outputs/ac_eval.py','--groups','G0','G1','G2','G3','G4','G5','G6','--device',a.device,'--first',80,'--last',80,'--frames',8,'--check','--out',out)
    if a.action=='ablation':
        prepare(out,A)
        for stage,first in [('main',80),('prior',70),('repeat',80)]:
            execute(out/'run_ablation.py','--out',out/stage,'--first',first,'--last',first+9,'--dev',a.device,*(['--save'] if stage=='main' else []))
        execute(out/'summary.py','main','prior','repeat')
    if a.action=='inference':
        prepare(out,I)
        execute(out/'experiment.py','all')
        execute(out/'repeat_cells.py')
        execute(out/'analysis.py','dev','main','repeat','timing')
        execute(out/'figures.py')
    if a.action=='stats':
        for src in [A,I]:
            target=out/src.name
            shutil.copytree(src,target,ignore=shutil.ignore_patterns('*.npy','*.png','*.html','__pycache__'))
        execute(out/'ablation/summary.py','main','prior','repeat')
        execute(out/'inference/analysis.py','dev','main','repeat','timing')
    print(out)
if __name__=='__main__':main()
