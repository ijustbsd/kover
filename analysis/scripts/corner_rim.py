from corner import *
from scipy.optimize import linear_sum_assignment
from pose_check import mask, measure, warp
# Inspect cut directions and stripes of an expanded set of border candidates.
REMOVE=[896,736,710,646,916,786,519,775,980]
ADD=[803,466,912,601,452,819,937,718,966]
CORNERS=[464,681,880,881]
def inventory():
    tokens=B0[RIM]
    listed=tokens//4
    target=np.r_[listed[~np.isin(listed,REMOVE)],ADD]
    print('valid',len(target))
    cost=np.load(HERE/'rank.npy')
    f,photos=cuts()
    p=f['profiles']
    top=cost.argmin(1)
    extra=np.array(REMOVE+ADD+CORNERS+[944,871,452,21,912,937,867,896,981,616,601,803,631,573,399,518,626,798,910,642,642,115,85,199,672])
    save(HERE/'special.jpg',mosaic(extra*4,photos,extra,7,.83))
    # Orient each outside stripe upwards.
    t=target*4+top[target]
    width=p[t//4,(t+1)%4,1]+p[t//4,(t+3)%4,1]
    h=p[t//4,t%4,8]+p[t//4,(t+2)%4,1]
    z=np.argsort(width-h+(t%2)*110)
    for i in (0,1):
        w=z[t[z]%2==i]
        save(HERE/f'group{i}.jpg',mosaic(t[w],photos,[f'{v//4}/{v%4} {round(a)} {round(b)}' for v,a,b in zip(t[w],width[w],h[w])],9,.58))
        print(i,len(w))
if __name__=='__main__':inventory()
