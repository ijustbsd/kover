"""Check for unassigned foreground near missed flat border pieces."""
from corner import *
from scipy.spatial import cKDTree
info=np.load(WORK/'registered.npz')
z=info['poses']
m=cv.imread(str(I/'raw_mask.png'),0)
im=cv.imread(str(I/'raw_table.jpg'))
y,x=np.where(m[::3,::3])
pts=np.column_stack([x*3,y*3])
tree=cKDTree(z[:,:2])
d,n=tree.query(pts)
u=np.zeros_like(m)
u[pts[:,1],pts[:,0]]=np.clip((d-53)*9,0,225).astype('uint8')
v=cv.GaussianBlur(u[::3,::3],(23,23),5)
y,x=np.where((cv.dilate(v,np.ones((33,33),'uint8'))==v)&(v>2))
order=np.argsort(-v[y,x].astype('i'))
cand=np.stack((x[order],y[order]),axis=-1)*3
keep=[]
for j,row in enumerate(cand):
    if not keep or np.linalg.norm(cand[keep]-row,axis=1).min()>59:keep.append(j)
    if len(keep)>=120:break
cand=cand[keep]
def draw(pts,labels,name,width=196,k=8):
    cards=[]
    for (x,y),label in zip(np.rint(pts).astype(int),labels):
        t=cv.getRectSubPix(im,(width,width),(int(x),int(y)))
        for j in tree.query_ball_point([x,y],width*.68):
            a,b=np.rint(z[j,:2]-[x,y]+width/2).astype('i')
            cv.circle(t,(a,b),6,(255,200,0),2)
            cv.putText(t,str(j),(a-17,b+23),0,.52,(250,180,0),2,cv.LINE_AA)
        cv.putText(t,str(label),(7,24),0,.65,(0,155,255),2,cv.LINE_AA)
        cards.append(t)
    while len(cards)%k:cards.append(np.zeros_like(cards[0]))
    save(HERE/(name+'.jpg'),sheet(cards,k),min(1.,1600/(width*k)))
print('gaps',len(order),v[y[order[:25]],x[order[:25]]],cand[:12])
draw(cand[:100],np.arange(100),'gaps',165,10)
np.save(HERE/'uncovered.npy',cand)
sus=np.array([820,880,702,681,897,710,304,631,803,912,466,601,452,819,937,916,399,881,775,518,726,756,573,867,794,659,799,980,798,384,653,464])
draw(z[sus,:2],sus,'inspect',242)
sus=np.array([966,718,622,763,452,937,710,944,896,980,916,798])
draw(z[sus,:2],sus,'context',358,4)
sus=np.array([93,968,163,405,623,179,249,569,28,156,794,464])
draw(z[sus,:2],sus,'lastbend',245,4)
print('low confident',np.argsort(z[:,6])[:25])
draw(z[np.argsort(z[:,6])[:40],:2],np.argsort(z[:,6])[:40],'low',228)
