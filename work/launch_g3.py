"""Launch G3 only when explicitly requested. Run with neuralmpm Python."""
import sys, subprocess, argparse
from pathlib import Path
root=Path(__file__).resolve().parents[1]
out=root/'runs/G3'
p=argparse.ArgumentParser()
m=p.add_mutually_exclusive_group()
m.add_argument('--start',action='store_true')
m.add_argument('--resume',action='store_true')
a=p.parse_args()
cmd=[sys.executable,'-B','-u','core/train.py','--train','data/WaterRamps/train','--valid','data/WaterRamps/valid',
     '--output',str(out)]+"""--epochs 26 --schedule-epochs 750 --grid-size 64 --width 64 --depth 4
     --steps-per-call 8 --autoregressive-steps 4 --sims-in-memory 16 --passes-over-buffer 20
     --batch-size 128 --micro-batch-size 32 --lr 0.001 --min-lr 0.00001 --use-schedulers
     --lambda-disp 0 --lambda-area 2436.2994 --area-epsilon 0.016 --val-steps 0
     --save-training-state --log-every 10""".split()
if a.resume:
    if not (out/'training_state.pt').is_file(): raise SystemExit('No saved G3 epoch')
    cmd.append('--resume')
print('cwd:',root,flush=True)
print(subprocess.list2cmdline(cmd),flush=True)
if a.start or a.resume:
    if a.start: out.mkdir(parents=True,exist_ok=False)
    with (out/'ac_console.log').open('a',encoding='utf-8') as f:
        with subprocess.Popen(cmd,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,encoding='utf-8',errors='replace',
                              env=dict(__import__('os').environ,PYTHONIOENCODING='utf-8')) as proc:
            for line in proc.stdout:
                print(line,end='',flush=True)
                f.write(line); f.flush()
            sys.exit(proc.wait())

