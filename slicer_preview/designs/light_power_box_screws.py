"""Each screw: thread past the nut (>= 0.5 wanted), and is the hole open to the tip?"""
import sys; sys.path.insert(0, '.')      # run from slicer_preview/
import numpy as np
from designs import light_power_box as P
def solid(fn,x,y,z): return bool(np.asarray(fn(np.array([[x]]),np.array([[y]]),z)).any())
rows=[('joint',P.JOINTS,P.ZF-1,6,2.8,(P.box,P.tray)),('cutoff',P.CO_HOLES,P.ZD+6+1.6,6,P.ZD+6-P.ROOF,(P.frame,)),
 ('frame lower',P.FR_BOSS[:1],P.ZD+3,10,P.ZD-1.6,(P.frame,P.box)),('frame + bracket',P.FR_BOSS[1:],P.ZD+5,10,P.ZD-1.6,(P.carrier,P.frame,P.box)),
 ('cover',P.COV_HOLES,P.ZW+2.5,10,P.ZW-2.2,(P.cover,P.box)),('bay cover',P.BAY_HOLES,P.ZB+2.5,10,P.ZB-2.0,(P.bay_cover,P.tray))]
for n,hs,head,Ln,nut,fns in rows:
    tip=head-Ln; blocked=[c for c in hs for z in np.arange(tip+.05,head+2,.2) for r in (0,1.4) if any(solid(f,c[0]+r,c[1],float(z)) for f in fns)]
    print(f'{n}: M3x{Ln}, {nut-2.2-tip:.1f} past the nut,', 'BLOCKED' if blocked else 'clear')
print(f'buck: M3x6, {6-1.6-P.ROOF-2.2:.1f} past the nut')
