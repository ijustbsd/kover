"""Local, closed exchanges within a single family of printed motifs."""
from corner_solve import *
from corner_eval import compare, recreate, scorepic

def search(b,n):
    z=b.copy()
    d=distances()[0]
    loss=np.load(HERE/'print_loss.npy')
    coarse=np.load(HERE/'coarse.npy')
    fine=np.load(HERE/'fine.npy')
    where=np.argsort(b//4)
    layer=np.minimum.reduce([ROW,COL,Y-1-ROW,X-1-COL])
    def assign(use,allowturn,base,pos,penalty):
        c=CELL[use]
        t=b[c,None]
        scores=[]
        for k in ([0,2] if allowturn else [0]):
            v=ortho(t,k)
            q=loss[v,c]+coarse[v,c]*base+np.minimum(fine[v,c],.26)*.42
            q+=neighbors(c,v,b,d)*pos
            q*=np.where(TR[c],1.3,1)
            q+=(v!=b[c])*np.where(TR[c],penalty,penalty*1.8)
            q+=(v%2!=b[c]%2)*20
            q+=(loss[v,c]==0)*20
            scores.append(q)
        i,j=linear_sum_assignment(np.min(scores,0))
        z[c[j]]=ortho(b[c[i]],2*np.argmin(scores,0)[i,j])
    # Only pieces showing red ground over the gold wave may be exchanged,
    # and only within the same orientation of the continuous stripe.
    ids,k=marked()
    fringe=(layer==1)&np.isin(b//4,ids)&(Q0<=1)&np.isin(ROW,[1,23])
    fringe&=~np.isin(CELL,[41,42,43,44,45,46,47,48,49,50,51,78,921,958])
    fringe&=TR|((Q0==0)&(COL>=14))
    fringe&=~np.isin(b//4,[909,534,990,572,957,83,641,548,976,642,895,910,710,936,979,968,650])
    mid=(layer>=2)&(layer<=3)&(Q0<2)&((Q0==0)|TR)&~np.isin(COL,[19,20])
    mid&=~np.isin(CELL,[105,116,117,145,156])
    mid&=~np.isin(b//4,ids) | TR
    mid&=RANGE
    w,ps,pen=[(.7,.14,.12),(.6,.3,.08),(.4,.08,.05),(1.,.18,.065)][n]
    for row in [1,23]:
        assign(fringe&(ROW==row),False,w,ps,pen)
    assign(mid,True,w,ps,pen)
    # Retain closed cycles hitting the screenshot, without touching the
    # remaining pieces. Preserve the perimeter and all four gold turns.
    left=set(CELL[z!=b])
    loops=[]
    while left:
        c=left.pop()
        loop=[c]
        v=where[z[c]//4]
        while v!=c:
            left.remove(v)
            loop.append(v)
            v=where[z[v]//4]
        if not any(TR[loop]):
            z[loop]=b[loop]
        else:
            loops.append(loop)
    print(n,loops,flush=True)
    assert np.array_equal(np.sort(z//4),CELL)
    return z

def examine(z,n):
    atlas,conflict=recreate(z)
    im=assemble(atlas,None)
    save(HERE/f'loops{n}.jpg',im[:5*CH,23*CW:])
    print(n,scorepic(assemble(atlas,K)),CELL[TR&conflict],flush=True)

if __name__=='__main__':
    b=np.load(HERE/'refined.npy')[3]
    variants=[]
    for i in range(4):
        z=search(b,i)
        variants.append(z)
        examine(z,i)
    np.save(HERE/'loops.npy',variants)
    # Preserve both gold runs. Compare alternatives for the lower-right
    # petal without disrupting the corresponding flower on the bottom.
    basis=variants[1].copy()
    basis[[70,72]]=variants[2][[70,72]]
    local=[]
    for j,donor in enumerate([None,717,859,141]):
        t=basis.copy()
        if donor is not None:
            t[[110,151,donor]]=[4*(b[donor]//4)+(2 if donor==141 else 0),4*964,4*436+2]
        assert np.array_equal(np.sort(t//4),CELL)
        if j in [1,2]:t[[69,73]]=b[[69,73]]
        examine(t,4+j)
        local.append(t)
    np.save(HERE/'local.npy',local)
