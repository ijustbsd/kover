from corner_rim import *
from scipy.ndimage import gaussian_filter1d
f,photos=cuts()
pos=np.argsort(B0//4)
ids=CELL[~RIM[pos]&~np.isin(CELL,ADD)]
data=[]
for i in ids:
    img=photos[i] if i in photos else read(i)
    b,g,r=cv.split(img.astype('f'))
    red=np.clip((r-g-16)/45,0,1)
    gold=np.clip((g-b-10)/20,0,1)*np.clip((g-55)/70,0,1)
    dark=np.clip((95-g)/52,0,1)
    bright=np.clip((g-115)/75,0,1)*np.clip((b-104)/75,0,1)
    cost=[]
    for turn in range(4):
        def strip(a):
            return gaussian_filter1d(np.rot90(a,turn)[:165,78:178].mean(1),1.9)
        w,p,q,s=map(strip,(gold,red,dark,bright))
        d=np.arange(67,126)
        c=w[d]*2+.85*p[d+11]+.75*p[d-11]-.55*p[d]+.42*p[d+27]-.6*s[d-15]-.73*w[d+12]+.35*strip(bright)[37]
        cost.append(c.max())
    data.append(cost)
a=np.array(data)
j=np.argsort(-a.max(1))[:80]
save(HERE/'last.jpg',mosaic(ids[j]*4+a.argmax(1)[j],photos,[f'{i} {v:.2f}' for i,v in zip(ids[j],a.max(1)[j])],10,.515))
