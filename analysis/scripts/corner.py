"""Catalogue all four outside runs, along with their actual inward neighbours."""
from alignment_base import *
from rim import read
from ornament_score import cuts
from print_fit import PARITY, SIDES
from fit import sheet
from realign import grid_image, RUN

HERE=I/'corner'
HERE.mkdir(exist_ok=True)
PREV=R/'before_corner'
if 'resnapshot' in sys.argv or (HERE/'baseline').exists():PREV=HERE/'baseline'
def snapshot():
    PREV.mkdir(exist_ok=True)
    for f in [R/s for s in ('final.npz','checks.npz','overall.json','assembly.jpg','assembly.json',
              'verified.json','kover-pages.zip','alternatives.json','steps.csv','alignment.json')]+[I/'combined_cost.npy']:
        if 'resnapshot' in sys.argv or not (PREV/f.name).exists():shutil.copyfile(f,PREV/f.name)
if __name__=='__main__':snapshot()
PRE=dict(np.load(PREV/'final.npz'))
B0=PRE['board'].ravel()
Q0=PRE['quality'].ravel()
GRID=np.load(RUN/'lattice.npy')
SIDELIST=[np.rot90(CELL.reshape(Y,X),i) for i in range(4)]
def oldatlas():
    with ZipFile(PREV/'kover-pages.zip') as z:
        return cv.imdecode(np.frombuffer(z.read('docs/assets/pieces.webp'),'uint8'),cv.IMREAD_UNCHANGED)
def ortho(t,k):
    return 4*(t//4)+(t+k)%4
def mosaic(tokens,photos,labels,cols=10,scale=.5):
    cards=[]
    for t,label in zip(tokens,labels):
        i,r=divmod(int(t),4)
        tile=np.rot90(photos[i] if i in photos else read(i),r).copy()
        cv.rectangle(tile,(0,225),(255,255),(0,0,0),-1)
        cv.putText(tile,str(label),(7,248),cv.FONT_HERSHEY_SIMPLEX,.78,(75,215,255),2,cv.LINE_AA)
        cards.append(tile)
    while len(cards)%cols:cards.append(np.zeros_like(cards[0]))
    return cv.resize(sheet(cards,cols),None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
def inspect():
    f,photos=cuts()
    cells=np.hstack([v[0] for v in SIDELIST])
    turns=np.hstack([np.full_like(v[0],k) for k,v in enumerate(SIDELIST)])
    tokens=ortho(B0[cells],turns)
    p=f['profiles']
    delta=p[tokens//4,tokens%4,16]
    save(HERE/'edges.jpg',mosaic(tokens,photos,[f'{c}  #{t//4}  {d:.1f}' for c,t,d in zip(cells,tokens,delta)],10,.55))
    for k,t in enumerate(SIDELIST):
        c=t[:3,1:-1]
        print('edge',k,'\n',B0[c]//4,'\n',B0[c]%2,'\n',Q0[c])
    patch=np.arange(5*X).reshape(5,X)[:,24:].ravel()
    save(HERE/'current.jpg',mosaic(B0[patch],photos,[f'{c}  #{t//4}' for c,t in zip(patch,B0[patch])],16,.49))
    pic=assemble(oldatlas(),None)
    save(HERE/'corner.jpg',pic[:7*CH,23*CW:])
    save(HERE/'opposite.jpg',pic[::-1,::-1][:7*CH,23*CW:])
    save(HERE/'box.jpg',cv.imread(str(I/'box_rect.jpg'))[:490,1920:])
    a=FROZEN['ref']
    save(HERE/'target.jpg',cv.resize(a[:7*K,23*K:],(17*CW,7*CH)))
if __name__=='__main__':inspect()
