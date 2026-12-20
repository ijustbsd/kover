"""Render each moved photograph separately. Keep all unrelated tiles unchanged."""
from corner_match import *
from alignment_color import apply_camera
from alignment_render import PITCH, encode, coords
from publish import make_sprite
from alignment_mesh import fit

def area(t):
    move=t!=B0
    m=move.reshape(Y,X)
    around=cv.dilate(m.astype('uint8'),cv.getStructuringElement(cv.MORPH_CROSS,(3,3))).astype(bool)
    return around.ravel()

def collect(t,check_pairs=None):
    b=t.reshape(Y,X)
    f,images=cuts()
    raw=np.load(HERE/'profiles.npy')
    p=np.where(FL[:,:,None],raw[:,:,7:14],raw[:,:,:7])
    _,_,ln,old,_=joint(B0,PRE['flags'],HERE)
    # New pieces use the outline fitted in the table photograph. Other
    # pieces retain the prior rendering along the locked centre cut.
    show=old.copy()
    ids=t[(t!=B0)|RIM]//4
    show[ids]=p[ids]
    param,flags,_=shared(p,FL,b)
    _,_,tab=shared(show,FL,b)
    moved=(t!=B0)|RIM
    disp=show.copy()
    problem=np.zeros(N,bool)
    for c in CELL:
        for s,d in [(1,1),(2,X)]:
            if SIDES[c,s]:continue
            n=c+d
            if not (moved[c] or moved[n]):continue
            l,r=t[c],t[n]
            i,n1=l//4,(l+s)%4
            j,n2=r//4,(r+s+2)%4
            if np.sign(show[i,n1,5])==np.sign(show[j,n2,5]):
                problem[[c,n]]=True
                if check_pairs is not None:check_pairs.add((int(c),int(n)))
                if not moved[c] or (s==2 and ROW[n]==1) or (s==1 and COL[n]==1):
                    disp[j,n2,5]*=-1
                else:disp[i,n1,5]*=-1
    tab=shared(disp,FL,b)[2]
    # Retain original middle seam on unaffected rows.
    for y in range(Y):
        if not moved[y*X+19:y*X+21].any():
            tab[y,19,1]=ln[y]
            tab[y,20,3]=ln[y]*np.float32([1,1,1,-1,1,-1,-1])
    return raw,images,param,flags,tab,problem

def recreate(t):
    raw,images,p,flags,tab,problem=collect(t)
    use=area(t)|RIM
    source=np.load(WORK/'registered.npz')['source']
    cameras=json.loads((OUT/'cameras.json').read_text())['cameras']
    level=.8
    atlas=np.load(OUT/'assigned.npy')
    def create(c):
        i,k=divmod(int(t[c]),4)
        x,y=COL[c],ROW[c]
        if use[c]:
            tile=make_sprite(i,k,p[y,x],flags[y,x],tab[y,x],images.get(i),True,trim_shadow=True)
        else:tile=atlas[y*T:(y+1)*T,x*T:(x+1)*T]
        balanced=apply_camera(tile.copy(),cameras[str(source[i])])
        atlas[y*T:(y+1)*T,x*T:(x+1)*T]=cv.addWeighted(tile,1-level,balanced,level,0)
    with ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(create,CELL))
    return atlas,problem

def scorepic(pic):
    return np.array([evaluate(pic,FROZEN['ref'],FROZEN['valid'],v)['luminanceCorrelation'] for v in
                     [ALL,TR,TR&EDGE,TR&(ROW>=2)&(ROW<=3)&(COL<=37),~TR,~TR&BAND]])
def report(img,label):
    save(HERE/(label+'.jpg'),img[:7*CH,23*CW:])
    save(HERE/(label+'_rim.jpg'),np.vstack([np.rot90(img,k)[:3*CH,:2200] for k in (0,2,1,3)]))
    print(label,scorepic(cv.resize(img,(X*K,Y*K),interpolation=cv.INTER_AREA)),flush=True)
if __name__=='__main__':
    cv.setNumThreads(1)
    before=np.load(OUT/'assigned.npy')
    report(assemble(before,None),'baseline')
    for n,t in enumerate(np.load(HERE/'boards.npy')):
        atlas,problem=recreate(t)
        report(assemble(atlas,None),'trial'+str(n))
        print('conflicts',CELL[TR&problem],flush=True)
