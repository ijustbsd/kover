"""Run offline integrity checks on exactly the files used in the browser."""
from common import *
from PIL import Image
from scipy.spatial import cKDTree

def js(name):
    raw=(WEB/(name+'.js')).read_text()
    return json.loads(raw.split('=',1)[1].strip().rstrip(';'))

def main():
    data,edges,opts=map(js,['puzzle','outlines','options'])
    pieces=data['pieces']
    count=len(pieces)
    assert len(edges)==len(opts)==count==1000
    assert len({(x,y) for _,x,y,*_ in pieces})==count
    wh=w,h=data['cols'],data['rows']
    pitch=data['pitch']
    assert sorted(a[0] for a in pieces)==list(range(count))
    assert all(0<=x<w and 0<=y<h and 0<u<1 and 0<v<1 for i,x,y,u,v,*_ in pieces)
    t=Image.open(WEB/'table.jpg')
    assert abs(t.width/t.height-4080/2160)<.002
    atlas=Image.open(WEB/'pieces.webp')
    assert atlas.size==(w*pitch,h*pitch)
    alpha=np.asarray(atlas.getchannel('A'))
    sizes=(alpha.reshape(h,pitch,w,pitch)>127).sum(axis=(1,3))
    assert sizes.min()>2000 and sizes.max()<pitch**2*.8
    f=np.load(R/'final.npz')
    lookup=np.load(I/'poses.npz')
    if bool(f.get('adjust',False)):
        if bool(f.get('ornament',False)):
            updated=np.load(I/'ornament'/'registered.npz')
            affected=np.load(I/'ornament'/'cuts.npz')['ids']
        else:
            updated=np.load(I/'right'/'registered.npz')
            affected=np.load(I/'right'/'realigned.npz')['ids']
        fixed=np.ones(count,bool)
        fixed[affected]=False
        assert np.array_equal(lookup['xy'][fixed],updated['xy'][fixed])
        offsets=(updated['xy']-lookup['xy'])*[4080,2160]
        assert np.max(np.linalg.norm(offsets,axis=1))<16
        lookup=updated
    centers=[]
    for n,(i,x,y,u,v,angle,q) in enumerate(pieces):
        assert np.max(np.abs(lookup['xy'][i]-[u,v]))<1e-5
        assert cv.pointPolygonTest(np.float32(edges[n]),(u,v),False)>=0
        assert all(j!=n and 0<=j<count and 0<=rotation<4 for j,rotation in opts[n])
        centers.append([u*t.width,v*t.height])
    if bool(f.get('corner', False)):
        warning_cells={int(k) for k in data['warnings']}
        assert warning_cells==set(np.flatnonzero(f['conflicting']))
        assert all(f['quality'].ravel()[c]==0 for c in warning_cells)
        assert all(isinstance(s,str) and s for s in data['warnings'].values())
        assert {77,78,118}<=warning_cells
        assert f['board'][0,-1]//4==464 and f['board'][1,-2]//4==93
        for n,choices in enumerate(opts):
            i,x,y,*_=pieces[n]
            for j,turn in choices:
                other,u,v,*_=pieces[j]
                trial=int(f['board'][v,u]-turn)%4
                assert np.roll(f['flags'][other],-trial).tolist()==[y==0,x==w-1,y==h-1,x==0]
    dx=cKDTree(centers).query(centers,k=2)[0][:,1].min()
    assert dx>15
    assert sorted((f['board']//4).ravel())==list(range(count))
    for n,(i,x,y,u,v,angle,q) in enumerate(pieces):
        token=f['board'][y,x]
        assert token//4==i and f['quality'][y,x]==q
        assert abs(lookup['poses'][i,2]+int(token%4)*np.pi/2-angle)<1e-5
        assert np.roll(f['flags'][i],-int(token%4)).tolist()==[y==0,x==w-1,y==h-1,x==0]
    report=dict(steps=count,tableSize=t.size,minimumSpacingPx=round(float(dx),1),spriteSize=atlas.size,
        quality=np.bincount(np.array(pieces)[:,-1].astype(int)),alternatives=np.bincount([len(a) for a in opts]))
    dump(R/'verified.json',report)
    print(report)
if __name__=='__main__':main()
