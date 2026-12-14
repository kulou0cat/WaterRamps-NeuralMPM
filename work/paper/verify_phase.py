from pathlib import Path
import csv
import numpy as np
d=Path(__file__).resolve().parent/'data'
with (d/'phase_check.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['group','scene']+['offset_'+str(i) for i in range(1,9)]+['mean_3_8'])
 for g in range(4):
    v=[]
    for i in range(80,90):
        x=np.loadtxt(d/'frames'/f'G{g}_{i}_frames.csv',skiprows=1,delimiter=',')
        row=x[:592,2].reshape(74,8).mean(0)
        v.append(row)
        w.writerow([g,i,*row,row[2:].mean()])
    v=np.array(v)
    print(g,v[:,1].mean(),v[:,2:].mean(),int((v[:,1]>v[:,2:].mean(1)).sum()))
