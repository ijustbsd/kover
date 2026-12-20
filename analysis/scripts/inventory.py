from fit import *
from scipy.ndimage import gaussian_filter

def reference():
    # Do detection on a single, uninterrupted view of the entire table.
    raw=photo(4701,2)
    ref=cv.warpPerspective(raw,np.diag([2.,2.,1.])@F@np.diag([.5,.5,1.]),(W*2,L*2))
    del raw
    poly=np.array([(17,810),(33,712),(75,602),(149,515),(254,449),(376,403),(491,392),
        (1180,378),(1290,390),(1402,427),(1502,504),(1577,603),(1615,700),(1620,856),(1570,990),
        (1470,1083),(1343,1148),(1180,1170),(438,1181),(270,1151),(153,1083),(67,984),(27,894)])
    region=cv.fillPoly(np.zeros(ref.shape[:2],'uint8'),[np.rint(2*project(poly*2.5,F)).astype('i')],1)
    # High frequency red and gold flecks distinguish cream carpet from the neutral tabletop.
    m=mask(ref,region)
    save(I/'raw_table.jpg',ref,1,97)
    save(I/'raw_mask.png',m)
    save(I/'raw_overview.jpg',ref,.17)
    return ref,m

def candidates(m):
    # Secondary peaks from a smoothed occupancy estimate in addition to the inradius peaks.
    c,r=seeds(m)
    d=cv.GaussianBlur(cv.resize(m,None,fx=.25,fy=.25,interpolation=cv.INTER_AREA),(0,0),4.5)
    y,x=np.where((cv.dilate(d,np.ones((15,15),np.uint8))==d)&(d>90))
    aux=np.column_stack((x,y))*4
    # Probe also the portions of crowded groups missed by the two local maxima methods.
    field=cv.distanceTransform(m,cv.DIST_L2,5)
    y,x=np.where(field[::19,::19]>10)
    dense=np.column_stack((x,y))*19
    return np.vstack([c,aux,dense[cKDTree(np.vstack([c,aux])).query(dense)[0]>17]])

def diagnostics(ref,c):
    stats(c)
    print('scores',c[920:1100:10,6])
    if len(c)<1000: return
    stats(c[:1000])
    np.save(I/'inventory.npy',c[:1000])
    for name,idx in [('edgecases',np.arange(960,min(1008,len(c)))),('check',np.arange(0,1000,21))]:
        idx=idx[:len(idx)//8*8]
        save(I/(name+'.jpg'),sheet(list(tiles(ref,c[idx],168,1)),8),.81)
    marked=ref.copy()
    for i,(x,y,a,w,h,f,s) in enumerate(c[:1000]):
        cv.circle(marked,(round(x),round(y)),12,(20,240,40) if i<950 else (255,70,0),-1)
    save(I/'coverage.jpg',marked,.2)

if __name__=='__main__':
    ref,m=reference()
    c=candidates(m)
    print('foreground',cv.countNonZero(m),'proposals',len(c),flush=True)
    raw=scan(m,c)
    np.save(I/'all_fits.npy',raw)
    c=unique(raw,62)
    diagnostics(ref,c)
