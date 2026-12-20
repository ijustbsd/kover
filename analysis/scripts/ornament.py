"""Preserve the previous web build and inspect the medallion and the inner frame."""
from print_fit import *
from publish import CW,CH,T,sequence
from zipfile import ZipFile
from fit import sheet

WORK=I/'ornament'
WORK.mkdir(exist_ok=True)
HISTORY=R/'before_ornament'
if 'resnapshot' in sys.argv or (WORK/'baseline').exists():HISTORY=WORK/'baseline'
def archive():
    HISTORY.mkdir(exist_ok=True)
    for p in [R/f for f in ['final.npz','assembly.jpg','assembly.json','verified.json','steps.csv',
                           'alternatives.json','kover-pages.zip','comparison.json','comparison.jpg']]+[I/'combined_cost.npy',RUN/'registered.npz',RUN/'joint.npz']:
        if 'resnapshot' in sys.argv or not (HISTORY/p.name).exists():shutil.copyfile(p,HISTORY/p.name)

if __name__=='__main__':archive()
LAST=dict(np.load(HISTORY/'final.npz'))
START=LAST['board'].ravel()
OLDQ=LAST['quality'].ravel()
DEPTH=np.minimum.reduce([ROW,COL,Y-1-ROW,X-1-COL])
BAND=(DEPTH>=1)&(DEPTH<=4)
TOP=(COL>=15)&(COL<=24)&(ROW>=5)&(ROW<=9)
BOTTOM=(COL>=15)&(COL<=24)&(ROW>=15)&(ROW<=19)
CAP=TOP|BOTTOM
# The close-up in row 11, column 25 had a strong match on the top of
# the medallion in both views. Require a replacement at least as convincing.
SUPPORT=CELL==424
VISIT=BAND|CAP|SUPPORT
LOCK=~VISIT

def get_atlas(old=True):
    if old:
        with ZipFile(HISTORY/'kover-pages.zip') as z:
            data=z.read('docs/assets/pieces.webp')
        return cv.imdecode(np.frombuffer(data,'uint8'),cv.IMREAD_UNCHANGED)
    return cv.imread(str(WEB/'pieces.webp'),cv.IMREAD_UNCHANGED)

def assemble(atlas,k=36):
    pitch=atlas.shape[1]//X
    assert atlas.shape[:2]==(Y*pitch,X*pitch)
    photo=np.full((Y*CH+pitch,X*CW+pitch,3),235,'uint8')
    for y,x in sequence():
        s=atlas[y*pitch:(y+1)*pitch,x*pitch:(x+1)*pitch]
        patch=photo[y*CH:y*CH+pitch,x*CW:x*CW+pitch]
        a=s[:,:,3:4].astype('f')/255
        patch[:]=patch*(1-a)+s[:,:,:3]*a
    top,left=(pitch-CH)//2,(pitch-CW)//2
    full=photo[top:top+Y*CH,left:left+X*CW]
    if k is None:return full
    return cv.resize(full,(X*k,Y*k),interpolation=cv.INTER_AREA)

def inspect():
    p,fresh,_=samples(True)
    d,m=[np.load(RUN/('adjusted_'+name+'.npz')) for name in ('direct','mirror')]
    sim=.55*d['score']+.45*m['score']
    delta=d['delta'][START,CELL]
    ref=np.load(RUN/'lattice.npy')
    save(WORK/'layout.jpg',assemble(get_atlas()))
    save(WORK/'target.jpg',grid_image(ref,projected('direct'),36))
    ids=START//4
    for name,scope in [('upper',TOP),('lower',BOTTOM),('band',BAND),('joint',VISIT&(abs(COL-19.5)<1))]:
        print(name,scope.sum(),np.bincount(OLDQ[scope],minlength=3),round(sim[START,CELL][scope].mean(),3),'seam',round(LAST['meanSeam'][scope].mean(),3))
    for j in [0,1]:
        for side in [0,1]:
            z=ROW if j==0 else COL
            print('frame',j,side)
            for n in range(1,5):
                hit=(z==(n if side==0 else (Y if j==0 else X)-1-n))&BAND
                idx=hit&(sim[START,CELL]>.58)
                if idx.any():print(n,hit.sum(),idx.sum(),np.median(delta[idx],axis=0),np.round(delta[idx].mean(0),1))
    for name,cols,scope in [('spine',4,(COL>=18)&(COL<=21)),('ends',10,CAP),('weakBand',10,BAND&(sim[START,CELL]<.5))]:
        pics=[]
        for loc in CELL[scope]:
            i,r=divmod(int(START[loc]),4)
            pic=np.rot90(fresh[i] if i in fresh else read(i),r).copy()
            cv.putText(pic,f'{loc}/{i}',(12,244),cv.FONT_HERSHEY_SIMPLEX,.80,(255,110,0),2,cv.LINE_AA)
            pics.append(pic)
        while len(pics)%cols:pics.append(np.zeros_like(pics[0]))
        if pics:save(WORK/(name+'.jpg'),sheet(pics,cols),.442 if name!='spine' else .32)
if __name__=='__main__':inspect()
