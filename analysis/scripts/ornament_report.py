"""Compare the same masks on two rendered sites, without matching individual pieces."""
from ornament import *
from comparison import evaluate,K
from PIL import ImageFont,ImageDraw,Image
import json

AREAS={'top':TOP,'bottom':BOTTOM,'frame':BAND,
       'north':BAND&(ROW<=4),'south':BAND&(ROW>=20),
       'west':BAND&(COL<=4)&(ROW>4)&(ROW<20),
       'east':BAND&(COL>=35)&(ROW>4)&(ROW<20)}
def reference():
    g=np.load(RUN/'lattice.npy')
    src=cv.imread(str(I/'box_rect.jpg'))
    v=cv.imread(str(I/'box_mask.png'),0)
    v[[0,-1],:]=v[:,[0,-1]]=0
    ref=grid_image(g,src,K)
    visible=grid_image(g,v,K)>250
    mask=cv.erode(visible.astype('uint8'),np.ones((27,27),'uint8')).astype(bool)
    return ref,mask

def font(size):
    for name in ('/System/Library/Fonts/Supplemental/Arial Bold.ttf','DejaVuSans.ttf'):
        try:return ImageFont.truetype(name,size)
        except OSError:pass
    return ImageFont.load_default()

def montage(a,b):
    # Place corresponding strips side by side and keep all crops at equal scale.
    w=600
    rows=[
        ('Верх медальона',(14,5,26,10)),
        ('Низ медальона',(14,15,26,20)),
        ('Верхняя полоса рамки',(1,1,39,5)),
        ('Нижняя полоса рамки',(1,20,39,24)),
        ('Левая полоса рамки',(1,1,5,24)),
        ('Правая полоса рамки',(35,1,39,24))]
    y=64
    canvas=Image.new('RGB',(w*2+66,1750),'#f8f5ee')
    draw=ImageDraw.Draw(canvas)
    for n,s in enumerate(('До','После')):
        draw.text((22+(w+22)*n,16),s,font=font(29),fill='#812731')
    for label,(x0,y0,x1,y1) in rows:
        draw.text((22,y),label,font=font(19),fill='#413735')
        y+=30
        for n,pic in enumerate([a,b]):
            strip=pic[K*y0:K*y1,K*x0:K*x1]
            if strip.shape[0]>strip.shape[1]:strip=np.rot90(strip)
            h=round(w*strip.shape[0]/strip.shape[1])
            img=Image.fromarray(cv.cvtColor(strip,cv.COLOR_BGR2RGB))
            canvas.paste(img.resize((w,h),Image.Resampling.LANCZOS),(22+(w+22)*n,y))
        y+=h+19
    canvas.crop((0,0,canvas.width,y+3)).save(R/'ornament.jpg',quality=96,subsampling=0)

def check():
    source,target=reference()
    folder=R
    if bool(np.load(R/'final.npz').get('aligned',False)):
        from alignment_base import ARCHIVE, atlas0
        folder=ARCHIVE
        new=assemble(atlas0(),K)
    else:
        new=assemble(get_atlas(False),K)
    old=assemble(get_atlas(True),K)
    save(WORK/'after.jpg',new)
    data=np.load(folder/'final.npz')
    b=data['board'].ravel()
    q=data['quality'].ravel()
    assert np.array_equal(b[LOCK],START[LOCK])
    assert np.array_equal(np.sort(b//4),CELL)
    steps=[json.loads((where/'assembly.json').read_text())['pieces'] for where in (HISTORY,folder)]
    assert all(p==t for p,t in zip(*steps) if LOCK[p[2]*X+p[1]])
    stats=dict(unique=int(len(np.unique(b//4))),unchangedOutside=int(LOCK.sum()),
        moved=int(np.sum(b//4!=START//4)),onlyTurned=int(np.sum((b//4==START//4)&(b!=START))),
        refinedCrops=len(np.load(WORK/'cuts.npz')['fresh']))
    for key,area in AREAS.items():
        a,c=[evaluate(im,source,target,area) for im in [old,new]]
        print(key,round(a['luminanceCorrelation'],4),round(c['luminanceCorrelation'],4),
              'error',a['meanAbsoluteError'],c['meanAbsoluteError'],'tentative',int(sum(q[area]==0)))
        stats[key]=dict(before=a,after=c,cells=int(area.sum()),changed=int(sum(b[area]!=START[area])),
                        quality=np.bincount(q[area],minlength=3))
    print('positions',stats['moved'],stats['onlyTurned'])
    montage(old,new)
    dump(R/'ornament.json',stats)
if __name__=='__main__':check()
