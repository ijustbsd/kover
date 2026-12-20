"""Test transfers of real cuts against the fixed print. Keep well-matched cells
and the revised outside stripe fixed during this final neighbour check."""
from corner_solve import *
from corner_render import recreate,scorepic
from alignment_mesh import field
from alignment_render import apply_to_tiles
from alignment_color import apply_camera

def residual():
    # Use a mask in the actual cut shape rather than a rectangular crop.
    # The assignment operates before the final geometry correction.
    g=FROZEN['ref']
    target=cv.cvtColor(g,cv.COLOR_BGR2GRAY).astype('f')
    valid=FROZEN['valid'].astype('f')
    a=cv.GaussianBlur(target,(0,0),K*.12)
    v=valid>0
    mu,sig=np.mean(a[v]),np.std(a[v])
    target=(a-mu)/sig
    old=assemble(oldatlas(),K)
    src=smooth(old)
    m,s=src[v].mean(),src[v].std()
    v=np.pad(valid,K)
    target=np.pad(target,K)
    def small(img):
        return cv.resize(img,(22,22),interpolation=cv.INTER_AREA)
    def vec(img):return img.reshape(len(img),-1)
    def windows(arr):
        return np.stack([small(arr[y*K+K//2:y*K+5*K//2,x*K+K//2:x*K+5*K//2]) for x,y in zip(COL[SLOTS],ROW[SLOTS])])
    r=windows(target)
    w=windows(v)
    # Balance brightness in the same units as in the web export.
    z=np.load(HERE/'photographs.npy')[IDS]
    cn=json.loads((OUT/'cameras.json').read_text())['cameras']
    sources=np.load(WORK/'registered.npz')['source'][IDS]
    amp,bias,red=np.float32([cn[str(i)] for i in sources]).T[:,:,None,None]
    mask=z[:,:,:,3]
    light=255*(z[:,:,:,0]+.06*z[:,:,:,1])
    light=light*(.2+.8*amp)+.8*bias*mask+42*red*np.maximum(z[:,:,:,1]-.04*mask,0.)
    signal=(light-m*mask)/s
    def blurred(t):
        return np.stack([small(cv.GaussianBlur(x,(0,0),Z*.12)) for x in t])
    weight=blurred(mask)
    normal=blurred(signal)/np.maximum(weight,.001)
    data=np.zeros((N*4,N),'f')
    for i in range(4):
        z=np.rot90(normal,i,axes=(1,2))
        g=np.rot90(weight,i,axes=(1,2))
        err=vec(g*z*z)@vec(w).T-2*vec(g*z)@vec(w*r).T+vec(g)@vec(w*r*r).T
        data[np.ix_(IDS*4+i,SLOTS)]=np.maximum(0,err)/121.
    np.save(HERE/'print_loss.npy',data)

def improve(t,loss,dist,n):
    b=t.copy()
    temp=np.load(HERE/'coarse.npy')+.78*np.load(HERE/'fine.npy')
    val=loss+temp*.86
    # A strong incumbent is harder to dislodge. The uninterrupted part
    # of the surrounding carpet carries the same weight as the crop.
    val[B0,CELL]-=np.choose(Q0,[.105,.25,.45])
    val[b,CELL]-=.039
    val[:,TR]*=1.33
    val[:,TR&EDGE]*=1.25
    q=np.load(HERE/'fine.npy')
    val+=.34*np.maximum(q-.20,0.)
    main=(Q0==0)|(B0!=t)
    free=main&RANGE&~TR
    free&=~np.isin(CELL,[*range(41,52),916])
    # Restrict changes to previously weak matches. No unrelated changes
    # to the central medallion or the visible left half are needed.
    free&=((B0!=t)|np.isin(B0//4,ADD))
    free&=(b%2==B0%2)
    def solve(cells,weight):
        ids=b[cells]//4
        cand=ids[:,None]*4+b[cells]%2
        scores=[]
        for v in (cand,cand+2):
            cost=val[v,cells]+weight*neighbors(cells,v,b,dist)
            cost+=(q[v,cells]>.34)*.22
            gold=np.isin(v//4,[350,569,32,463,64,171,710,8,223,968,519,163,179])
            cost+=gold*(TR[cells]&~EDGE[cells]&(ROW[cells]<=3))*.65
            scores.append(cost)
        i,j=linear_sum_assignment(np.minimum(*scores))
        b[cells[j]]=cand[i,j]+2*(scores[0][i,j]>scores[1][i,j])
    strength=(.23,.18,.28,.13)[n]
    solve(CELL[free],strength*.24)
    for _ in range(4):
        for k in range(2):
            solve(CELL[free&((COL+ROW)%2==k)],strength)
    # Discard changes unrelated to a border correction or the screenshot,
    # unless a complete exchange markedly improves measured photo agreement.
    remaining=set(CELL[B0!=b])
    while remaining:
        c=remaining.pop();cycle=[c]
        v=POS[b[c]//4]
        while v!=c:
            remaining.remove(v)
            cycle.append(v)
            v=POS[b[v]//4]
        if (TR[cycle]|RIM[cycle]).any():continue
        delta=loss[B0[cycle],cycle]-loss[b[cycle],cycle]
        if delta.mean()<.45:b[cycle]=B0[cycle]
    # The dot near the star has the right colour in either orientation,
    # but only one continues the horizontal stripe in both directions.
    if b[70]//4==569 and b[881]//4==315:
        b[70],b[881]=4*315+3,4*569
    assert np.array_equal(np.sort(b//4),CELL)
    return b

if __name__=='__main__':
    cv.setNumThreads(1)
    residual()
    d=distances()[0]
    loss=np.load(HERE/'print_loss.npy')
    base=np.load(HERE/'boards.npy')
    result=[]
    for j,b in enumerate(base):
        a=improve(b,loss,d,j)
        print(j,'changed',sum(a!=B0),sum((a!=B0)&TR),'gain',round(float((loss[b,CELL]-loss[a,CELL]).sum()),3))
        result.append(a)
    np.save(HERE/'refined.npy',result)
