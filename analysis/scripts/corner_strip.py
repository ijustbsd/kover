"""Inspect the border turn on the actual source photos and its neighbouring band."""
from corner_eval import *

def inspect_strip():
    t=np.load(HERE/'refined.npy')[3]
    _,ims,p,flags,tab,bad=collect(t)
    u=np.r_[np.arange(23,40),np.arange(63,80),np.arange(103,120),np.arange(143,160)]
    labels=[f'{c} #{a//4}/{a%4}' for c,a in zip(u,t[u])]
    save(HERE/'strip.jpg',mosaic(t[u],ims,labels,9,.654))
    u=np.array([38,39,37,76,77,78,79,117,118,119,158,159])
    save(HERE/'turn.jpg',mosaic(t[u],ims,[f'{c} #{a//4}/{a%4}' for c,a in zip(u,t[u])],4,.95))

if __name__=='__main__':inspect_strip()
