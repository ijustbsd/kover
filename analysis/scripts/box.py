from box_view import image
from rim import *

BOX='20261220_151333.jpg'
U,V=3600,2250
def reference():
    im=image(BOX)
    src=np.float32([[32,182],[1544,206],[1509,1118],[56,1126]])*im.shape[1]/1600
    dst=np.float32([[0,0],[U,0],[U,V],[0,V]])
    b=cv.warpPerspective(im,cv.getPerspectiveTransform(src,dst),(U,V))
    # Cover text and logos are ignored in the estimation of the print extent.
    m=np.full((V,U),255,np.uint8)
    cv.fillPoly(m,[np.int32([[1765,0],[U,0],[U,460],[2020,460]])],0)
    m[1810:,3200:]=0
    save(I/'box_rect.jpg',b,1,98)
    save(I/'box_pattern.jpg',b,.35)
    save(I/'box_mask.png',m)
    return b,m

def sift():
    im,m=reference()
    algo=cv.SIFT_create(contrastThreshold=.03)
    def desc(im,m):
        k,d=algo.detectAndCompute(cv.cvtColor(im,cv.COLOR_BGR2GRAY),m)
        return np.float32([[*p.pt,p.size,p.angle] for p in k]),np.sqrt(d/d.sum(1,keepdims=True))
    ky,dy=desc(im,m)
    print('reference',len(ky),flush=True)
    tree=cv.FlannBasedMatcher(dict(algorithm=1,trees=5),dict(checks=96))
    tree.add([dy]);tree.train()
    data=[]
    a=np.load(I/'profiles.npy')
    for i in range(len(a)):
        mm=cv.rectangle(np.zeros((256,256),'uint8'),(75,80),(181,176),255,-1)
        mm[75:102,105:151]=0
        mm[154:181,105:151]=0
        k,d=desc(read(i),mm)
        if len(k)<2:continue
        for first,second in tree.knnMatch(d,k=2):
            r=first.distance/second.distance
            if r>.89:continue
            x,y,size,theta=k[first.queryIdx]
            X,Y,sz,ang=ky[first.trainIdx]
            t=(theta-ang)/90
            angle=round(t)%4
            scale=sz/size
            if abs(t-round(t))>.15 or not .25<scale<1.4:continue
            c,s=np.cos(t*np.pi/2),np.sin(t*np.pi/2)
            xx=X-scale*(c*(x-128)+s*(y-128))
            yy=Y-scale*(s*(128-x)+c*(y-128))
            data.append([i,angle,xx,yy,scale,r,t-round(t),first.distance])
    a=np.array(data)
    np.save(I/'box_sift.npy',a)
    for thr in [.65,.75,.82,.89]:
        z=a[a[:,5]<thr]
        print(thr,len(z),len(np.unique(z[:,0])),np.round(np.percentile(z[:,4],[5,25,50,75,95]),3))
    print('medians by scale',np.histogram(a[a[:,5]<.82,4],np.arange(.25,1.41,.05)))
    f=np.load(I/'flat.npy')
    l=a[(a[:,5]<.8)&(f.sum(1)[a[:,0].astype('i')]>0)]
    print('borders',l.shape)
    print(np.round(l[:18],2))
    dst=cv.resize(im,(1200,750))
    for i,rot,x,y,scale,r,err,d in a:
        if r<.8:
            cv.circle(dst,(round(x/3),round(y/3)),5,(0,255,255) if f[int(i)].any() else (255,255,0),1)
    save(I/'votes.jpg',dst)
if __name__=='__main__':sift()
