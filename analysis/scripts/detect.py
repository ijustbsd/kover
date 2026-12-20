from table import *
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

def mask(im, region=None):
    # The nearly neutral table has low local contrast, even in shadows.
    a=cv.resize(im,(W*2,L*2),interpolation=cv.INTER_AREA)
    b,g,r=cv.split(cv.GaussianBlur(a,(3,3),.6))
    g0=cv.GaussianBlur(cv.resize(g,(W//5,L//5)),(0,0),16)
    base=cv.resize(g0,g.shape[::-1])
    fg=((g<np.minimum(163,base.astype('i')-22)) | (cv.subtract(r,b)>24) | (cv.subtract(g,b)>18))
    bg=(r<8)&(b<8)&(g<8)
    bg=cv.morphologyEx(np.uint8(bg),cv.MORPH_OPEN,np.ones((19,19),np.uint8))
    fg[cv.dilate(bg,np.ones((7,7),np.uint8))>0]=False
    # Bound the actual white tabletop. Avoid the area outside the curved ends.
    poly=np.array([(46,1040),(90,690),(240,396),(505,175),(870,60),(3180,40),(3510,108),(3820,310),(3960,510),(4060,800),(4090,1210),(4000,1530),(3720,1810),(3280,2005),(880,2020),(480,1890),(165,1590),(64,1330)])
    if region is None: region=cv.fillConvexPoly(np.zeros_like(g),np.int32(poly*2),1)
    m=255*fg.astype('uint8')*region
    ell=lambda r:cv.getStructuringElement(cv.MORPH_ELLIPSE,(r,r))
    m=cv.morphologyEx(m,cv.MORPH_CLOSE,ell(7))
    m=cv.morphologyEx(m,cv.MORPH_OPEN,ell(9))
    return m

def seeds(m):
    d=cv.distanceTransform(m,cv.DIST_L2,5)
    d=cv.GaussianBlur(d,(9,9),2)
    y,x=np.where((cv.dilate(d,np.ones((21,21),np.uint8))==d)&(d>13))
    p=np.column_stack((x,y))
    tree=cKDTree(p)
    skip=np.zeros(len(x),bool)
    ids=[]
    for i in np.argsort(-d[y,x]):
        if skip[i]:continue
        ids.append(i)
        skip[tree.query_ball_point(p[i],55)]=True
    p=p[ids]
    return p,d[p[:,1],p[:,0]]

def diagnostic(m,c,r):
    cnts,_=cv.findContours(m, cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    print('area',m.sum()/255,'islands',len(cnts),'peaks',len(c),np.percentile(r,[0,5,20,50,95,100]))
    print('contour areas',np.histogram([cv.contourArea(v) for v in cnts],[0,200,1000,3000,4500,5500,6500,7500,8500,9500,11000,15000,20000,50000,1e9]))
    a=cv.cvtColor(m,cv.COLOR_GRAY2BGR)
    for p in c:cv.circle(a,p,7,(0,0,255),-1)
    save(I/'clusters.jpg',a[1740:2450,3640:4780])
    out=[]
    for v in sorted(cnts,key=cv.contourArea):
        if 4700<cv.contourArea(v)<10600:
            x,y,w,h=cv.boundingRect(v)
            if w<168 and h<168:
                tile=np.zeros((172,172),np.uint8)
                cv.drawContours(tile,[v-np.int32([x+w//2-86,y+h//2-86])],-1,255,-1)
                out.append(tile)
    a=np.stack([out[i] for i in np.linspace(0,len(out)-1,60).astype(int)]).reshape(6,10,172,172).transpose(0,2,1,3).reshape(1032,1720)
    save(I/'silhouettes.jpg',a,.72)
    save(I/'mask.png',m)
    save(I/'allSeeds.jpg',cv.resize(m,(W//3,L//3)))
    np.savez(I/'seeds.npz',xy=c,r=r)
if __name__=='__main__':
    m=mask(cv.imread(str(I/'table.jpg')))
    diagnostic(m,*seeds(m))
