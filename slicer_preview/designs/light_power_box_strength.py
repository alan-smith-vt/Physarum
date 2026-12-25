"""Bending along the whole joint. The moment passes from tray to box as a couple at the two ends of the overlap, so at x the
tray carries (tip - x) / L of it and the box the rest; capacity = section modulus / share. Adapter and belt plate ignored."""
import sys, importlib.util; sys.path.insert(0, '.')      # run from slicer_preview/
import numpy as np
def load(f):
    sp=importlib.util.spec_from_file_location('m',f); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
h=.1
def S(P,fn,x):
    y=np.arange(P.Y0,P.YB-.7,h)[:,None]; z=np.arange(h/2,P.ZF,h)
    w=np.array([np.broadcast_to(fn(np.array([[x]]),y,float(q)),y.shape).sum()*h for q in z]); A=w.sum()*h
    if A<5: return 0
    c=(w*z).sum()*h/A; I=(w*(z-c)**2).sum()*h; k=z[w>.3]; return I/max(c-k.min()+h/2,k.max()-c+h/2)
for n,f in (('joint','designs/light_power_box.py'),):
    P=load(f); a,b=P.FLX,P.X0-.7; L=b-a; t=[];q=[]
    for x in np.arange(a-.6,P.X0+3,.4):
        u=min(max((b-x)/L,0),1)
        if u>.02 : t.append((S(P,P.tray,x)/u,x))
        if u<.98 : q.append((S(P,P.box,x)/(1-u),x))
    print(f'{n}: tray weakest {min(t)[0]:.0f} at x {min(t)[1]:.0f}; box weakest {min(q)[0]:.0f} at x {min(q)[1]:.0f}   (first flat flange: 194)')
