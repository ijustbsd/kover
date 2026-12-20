"""Refit the visible shape independently of the earlier assignment at the centre joint."""
from ornament import *
from pose_check import mask, warp, measure, scan
from table import B

def search(ids):
    pitch=204
    grid=np.zeros((((len(ids)+15)//16)*pitch,16*pitch),'uint8')
    y,x=np.divmod(np.arange(len(ids)),16)
    centers=np.stack([x*pitch+pitch//2,y*pitch+pitch//2],1)
    images=[read(i) for i in ids]
    for im,(x,y) in zip(images,centers):
        grid[y-85:y+85,x-85:x+85]=cv.resize(mask(im),(170,170),interpolation=cv.INTER_NEAREST)
    save(WORK/'silhouettes.png',grid)
    poses=scan(grid,centers,flexible=True)
    poses[:,:2]=(poses[:,:2]-centers)*256/170
    poses[:,2]=(poses[:,2]+np.pi/2)%np.pi-np.pi/2
    crops=np.stack([warp(im,b) for im,b in zip(images,poses)])
    return poses,crops

def choose(normal,opposite):
    gain=normal[:,:,14]-opposite[:,:,14]
    top=gain.argmax(1)
    use=(gain>.19)&(top[:,None]==np.arange(4))
    loss=np.where(use,opposite[:,:,14]+.11,normal[:,:,14]).mean(1)
    return loss,use,gain

def main():
    q=np.load(I/'poses.npz')['poses']
    raw,earlier,turns=samples(True)
    region=VISIT&~SUPPORT
    ids=START[region]//4
    old=np.load(HISTORY/'registered.npz')['poses']
    current=np.stack([earlier[i] if i in earlier else read(i) for i in ids])
    poses,crops=search(ids)
    base=measure(current,old[ids,3:5])
    base_opp=measure(current,old[ids,3:5],True)
    new=measure(crops,poses[:,3:5])
    new_opp=measure(crops,poses[:,3:5],True)
    l0,_,_=choose(base,base_opp)
    l1,_,_=choose(new,new_opp)
    gain=l0-l1
    radius=np.linalg.norm(poses[:,:2],axis=1)
    adopt=(gain>.064)&(poses[:,6]>4.1)&(radius<31)&(l1<.68)
    sel=ids[adopt]
    for i,im,pose in zip(sel,crops[adopt],poses[adopt]):
        earlier[i]=im
        turns[i]=pose
    raw[ids]=np.where(adopt[:,None,None],new,base)
    opposite=np.load(RUN/'opposite.npy')
    alt=np.where(adopt[:,None,None],new_opp,base_opp)
    opposite[ids,:,:7]=alt[:,:,:7]
    opposite[ids,:,7]=alt[:,:,14]
    _,swap,diff=choose(raw[ids],alt)
    # Retain all measurements, including both alternatives at the join.
    flipped=np.zeros((N,4),bool)
    flipped[ids]=swap
    # Keep the contours of the fixed section of the seam exactly as displayed.
    tok=START[LOCK&(COL==SIDE)]
    fixed=tok//4,(tok+3)%4
    flipped[fixed]=np.load(HISTORY/'joint.npz')['refitted'][ROW[LOCK&(COL==SIDE)]]
    used=sorted(earlier)
    info=dict(np.load(I/'poses.npz'))
    for i,move in turns.items():
        dx,dy,da=move[:3]
        z=info['poses'][i]
        c,s=np.cos(z[2]),np.sin(z[2])
        z[:2]+=np.array([dx*c-dy*s,dx*s+dy*c])*2/3
        z[2]+=da
        z[3:5]=move[3:5]
        info['ref'][i]=project(z[None,:2]/2,B)[0]
        info['xy'][i]=(info['ref'][i]-[0,870])/[4080,2160]
    np.savez(WORK/'registered.npz',**info)
    np.savez(WORK/'cuts.npz',ids=used,images=np.stack([earlier[i] for i in used]),
             transform=np.stack([turns[i] for i in used]),fresh=sel,profiles=raw,opp=opposite,
             swapped=flipped,gain=gain,loss=np.minimum(l0,np.where(adopt,l1,np.inf)))
    print('adopted',len(sel),'turns > 10°',np.sum(adopt&(abs(poses[:,2])>.175)),
          'irregular',swap.sum(),'in caps',swap[CAP[region]].sum())
    for selmask,name in [(adopt,'adjusted'),(swap.any(1),'exceptions')]:
        pics=[]
        for j in np.where(selmask)[0]:
            a=current[j]
            b=(crops if adopt[j] else current)[j].copy()
            cv.putText(b,str(ids[j]),(12,246),cv.FONT_HERSHEY_SIMPLEX,.85,(255,110,0),2,cv.LINE_AA)
            pics.append(np.hstack([a,b]))
        if pics:
            while len(pics)%5:pics.append(np.zeros_like(pics[0]))
            save(WORK/(name+'.jpg'),sheet(pics,5),.34)
if __name__=='__main__':main()
