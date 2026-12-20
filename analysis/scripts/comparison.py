"""Check the rendered puzzle against the visible print, before/after on identical crops."""
from print_fit import *
from PIL import ImageFont, ImageDraw, Image
from zipfile import ZipFile
from publish import sequence, T, CW, CH
import json

K=36
def render(folder):
    if folder==BASE:
        with ZipFile(folder/'kover-pages.zip') as z:
            data=z.read('docs/assets/pieces.webp')
    else:
        data=(WEB/'pieces.webp').read_bytes()
    atlas=cv.imdecode(np.frombuffer(data,'uint8'),cv.IMREAD_UNCHANGED)
    picture=np.full((Y*CH+T,X*CW+T,3),235,'uint8')
    for y,x in sequence():
        sprite=atlas[y*T:(y+1)*T,x*T:(x+1)*T]
        part=picture[y*CH:y*CH+T,x*CW:x*CW+T]
        alpha=sprite[:,:,3:4].astype('f')/255
        part[:]=part*(1-alpha)+sprite[:,:,:3]*alpha
    y,x=(T-CH)//2,(T-CW)//2
    full=picture[y:y+Y*CH,x:x+X*CW]
    save(RUN/('before.jpg' if folder==BASE else 'after.jpg'),full,.52)
    return cv.resize(full,(X*K,Y*K),interpolation=cv.INTER_AREA)

def evaluate(im,ref,valid,area):
    # Score the whole displayed rectangle, including the seams. Both versions
    # use one fixed registration. No per-piece shifts or search at evaluation.
    m=valid&np.repeat(np.repeat(area.reshape(Y,X),K,axis=1),K,axis=0)
    def smooth(a):
        return cv.GaussianBlur(cv.cvtColor(a,cv.COLOR_BGR2GRAY).astype('f'),(0,0),K*.12)
    r=smooth(ref)
    s=smooth(im)
    return dict(luminanceCorrelation=round(float(np.corrcoef(s[m],r[m])[0,1]),4),
        meanAbsoluteError=round(float(np.abs(s[m]-r[m]).mean()),3),pixels=int(m.sum()))

def comparison(a,b):
    h,w=15*K,17*K
    canvas=Image.new('RGB',(2*w+54,h+83),'#f5f0e6')
    d=ImageDraw.Draw(canvas)
    for font in ('/System/Library/Fonts/Supplemental/Arial Bold.ttf','DejaVuSans.ttf'):
        try:face=ImageFont.truetype(font,24);break
        except OSError:face=None
    for n,(label,pic) in enumerate([('До',a),('После',b)]):
        x=18+n*(w+18)
        if face is not None:d.text((x+2,16),label,font=face,fill='#332820')
        else:d.text((x+2,16),['Before','After'][n],fill='#332820')
        area=pic[5*K:20*K,18*K:35*K]
        canvas.paste(Image.fromarray(cv.cvtColor(area,cv.COLOR_BGR2RGB)).resize((w,h)),(x,58))
    canvas.save(R/'comparison.jpg',quality=96,subsampling=0)

def check():
    prev,current=[np.load(dir/'final.npz') for dir in (BASE,R)]
    b=current['board'].ravel()
    steps=[json.loads((dir/'assembly.json').read_text())['pieces'] for dir in (BASE,R)]
    assert all(x==y for x,y in zip(*steps) if x[1]<SIDE)
    assert np.array_equal(PRE[~RIGHT],b[~RIGHT])
    before,after=map(render,(BASE,R))
    comparison(before,after)
    target=cv.imread(str(I/'box_rect.jpg'))
    visible=cv.imread(str(I/'box_mask.png'),0)
    visible[[0,-1],:]=visible[:,[0,-1]]=0
    grid=np.load(RUN/'lattice.npy')
    ref=grid_image(grid,target,K)
    valid=grid_image(grid,visible,K)>250
    valid=cv.erode(valid.astype('uint8'),np.ones((27,27),'uint8')).astype(bool)
    report=dict(fixedLeft=int(sum(~RIGHT)),unique=len(np.unique(b//4)),
        positionsChanged=int(sum(PRE//4!=b//4)),onlyTurned=int(sum((PRE//4==b//4)&(PRE!=b))),
        rows=[6,20],columns=[21,35],centrePieces=int(sum(CENTRE)))
    assert report['unique']==N
    for name,area in [('centreRight',CENTRE),('medallionRight',CENTRE&(COL<29)&(ROW>=7)&(ROW<=17)),
                      ('right',RIGHT),('left',~RIGHT)]:
        report[name]=dict(before=evaluate(before,ref,valid,area),after=evaluate(after,ref,valid,area))
    report['centreQuality']=[np.bincount(npz['quality'].ravel()[CENTRE],minlength=3) for npz in (prev,current)]
    dump(R/'comparison.json',report)
    print(report)
    assert report['centreRight']['after']['luminanceCorrelation']>report['centreRight']['before']['luminanceCorrelation']
if __name__=='__main__':
    # After the later frame refinement the original left-half lock belongs
    # to the archived comparison, not to the currently active web build.
    if bool(np.load(R/'final.npz').get('aligned',False)):
        from overall import main as latest
        latest()
    elif bool(np.load(R/'final.npz').get('ornament',False)):
        from ornament_report import check as latest
        latest()
    else:check()
