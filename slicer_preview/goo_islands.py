"""Print islands in a finished .goo (python goo_islands.py out/part.goo): anything that starts with nothing under it. Every layer, ~0.11 mm pixels."""
import sys, os; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'chromosome')]
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from scipy import ndimage
import goo_punch_hole_v2 as G
F=sys.argv[1]
def dec(rle): return (np.asarray(G.goo_decode(rle,15120,6230)).reshape(6230,15120)>0)[::6,::8]
def run(a):
    k0,rles=a; out=[]; prev=dec(rles[0])
    for i,r in enumerate(rles[1:],1):
        s=dec(r); lab,n=ndimage.label(s,np.ones((3,3))); ok=set(np.unique(lab[prev&s]).tolist())
        for j in set(range(1,n+1))-ok:
            yy,xx=np.nonzero(lab==j); out.append((k0+i,round(xx.mean()*.112,1),round(yy.mean()*.114,1),round(len(xx)*.0128,2)))
        prev=s
    return out
if __name__=='__main__':
    import io,contextlib
    with contextlib.redirect_stdout(io.StringIO()): _,L,*_=G.parse_goo(Path(F).read_bytes())
    R=[l[1] for l in L]; C=max(20,len(R)//32)
    jobs=[(k,R[k:k+C+1]) for k in range(0,len(R)-1,C)]
    with ProcessPoolExecutor(10) as ex: o=[i for p in ex.map(run,jobs) for i in p]
    big=[i for i in o if i[3]>=.15]
    print(F,len(R),'layers:',len(o),'islands,',len(big),'over 0.15 mm2',big[:12])
