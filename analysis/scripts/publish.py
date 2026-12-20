"""Export photographed pieces, paired seam outlines and table locations for the static viewer."""
from arrange import *
from table import B
from PIL import Image
import shutil
from scipy.ndimage import distance_transform_edt
import sys

# Sprite pitch and size of the rectangular core (without tabs).
T=160
CW,CH=88,98
def contour(p,flat,side):
    x,y=path(p[None],flat)
    return np.stack([x[0],-y[0]],axis=1)@np.array([[[1,0],[0,1]],[[0,1],[-1,0]],[[-1,0],[0,-1]],[[0,-1],[1,0]]],dtype='f')[side]

def make_sprite(i,rotation,p,flags,seams,photo=None,clean=False,trim_shadow=False):
    # Map the physical piece to a common cell. Keep the photo texture, adjust the
    # boundary by a few pixels where the two views disagree along a shared cut.
    im=np.rot90(read(i) if photo is None else photo,rotation).copy()
    ext=p[:,1]
    src=[]
    dst=[]
    for k in range(4):
        prof=p[k].copy()
        left=ext[(k-1)%4]
        right=ext[(k+1)%4]
        prof[0]=left+right
        points=contour(prof,flags[k],k)
        axis=np.float32([[1,0],[0,1],[-1,0],[0,-1]])[k]
        points[:16]+=(right-left)*.5*np.linspace(1,0,16)[:,None]*axis
        points[-16:]+=(right-left)*.5*np.linspace(0,1,16)[:,None]*axis
        src.append(points)
        dst.append(contour(seams[k],flags[k],k))
    src=np.vstack(src)+128.
    dst=np.vstack(dst)+T/2
    # Smoothly interpolate deviations from an affine fit by thin plate splines.
    from scipy.interpolate import RBFInterpolator
    dm=dst.reshape(4,53,2)[:,:52:4].reshape(-1,2)
    sm=src.reshape(4,53,2)[:,:52:4].reshape(-1,2)
    ridge=RBFInterpolator(dm,sm,smoothing=22,degree=1)
    y,x=np.mgrid[:T:4,:T:4].astype('f')+1.5
    grid=ridge(np.stack([x,y],axis=-1).reshape(-1,2)).reshape(*y.shape,2).astype('f')
    uv=cv.resize(grid,(T,T),interpolation=cv.INTER_CUBIC)
    alpha=cv.fillPoly(np.zeros((T*3,T*3),'uint8'),[np.rint(dst*3).astype('i')],255)
    alpha=cv.resize(alpha,(T,T),interpolation=cv.INTER_AREA)
    sampled=cv.remap(im,uv,None,cv.INTER_LINEAR)
    # Extend the print to the cut wherever neutral table or contact shadow leaked in.
    b,g,r=cv.split(sampled)
    table=(g>(115 if clean else 150))&(cv.subtract(r,b)<19)&(cv.subtract(g,b)<12)
    if trim_shadow:
        # In narrow sockets the cast shadow is substantially darker than
        # the tabletop. Only disregard low-chroma areas connected to the cut.
        grey=(g>60)&(cv.absdiff(r,b)<18)&(cv.absdiff(g,b)<14)
        rim=cv.erode(alpha,np.ones((13,13),'uint8'))<180
        count,labels=cv.connectedComponents(grey.astype('uint8'))
        table|=grey&np.isin(labels,np.unique(labels[grey&rim]))
    inside=cv.erode(alpha,np.ones((5,5),'uint8'))>180
    eligible=inside&~table
    if eligible.any():
        nearest=distance_transform_edt(~eligible,return_distances=False,return_indices=True)
        border=(alpha>0)&(~inside|table)
        sampled[border]=sampled[nearest[0][border],nearest[1][border]]
    return np.dstack([sampled,alpha])

def shared(par,flat,board):
    # Seam profiles mirrored at their joint. Use the measured offsets, depths and necks.
    tab=np.zeros((Y,X,4,7),'f')
    params=np.zeros_like(tab)
    flags=np.zeros((Y,X,4),bool)
    for y,x in np.ndindex(Y,X):
        i,k=divmod(int(board[y,x]),4)
        params[y,x]=np.roll(par[i],-k,axis=0)
        flags[y,x]=np.roll(flat[i],-k)
    for y,x in np.ndindex(Y,X):
        for s,(dy,dx) in enumerate(DIRECTIONS):
            span=(CW,CH)[s%2]
            half=(CH,CW)[s%2]/2
            if y+dy in range(Y) and x+dx in range(X):
                a=params[y,x,s]
                b=params[y+dy,x+dx,(s+2)%4]
                shift=np.clip((a[3]-b[3])/3,-7,7)
                rad=np.clip((a[4]+b[4])/3,10,15)
                depth=np.clip((a[5]-b[5])/3,-26,26)
                lean=np.clip((a[6]-b[6])/3,-3,3)
                tab[y,x,s]=[span,half,0,shift,rad,depth,lean]
            else:
                tab[y,x,s]=[span,half,0,0,0,0,0]
    return params,flags,tab

def sequence():
    # Corners, then the perimeter clockwise, followed by connected inner rings.
    order=[(0,0),(0,X-1),(Y-1,X-1),(Y-1,0)]
    for layer in range((Y+1)//2):
        top,bottom=layer,Y-1-layer
        left,right=layer,X-1-layer
        order += [(top,x) for x in range(left,right+1)]
        order += [(y,right) for y in range(top+1,bottom+1)]
        order += [(bottom,x) for x in range(right-1,left-1,-1)]
        order += [(y,left) for y in range(bottom-1,top,-1)]
    return list(dict.fromkeys(order))

def export(board,flat,quality,mode,*,profiles=None,locked_seam=None,photos=None,registration=None,clean_cells=None,display_cuts=None,rendered=None):
    info=np.load(I/'poses.npz') if registration is None else registration
    if photos is None:photos={}
    a=np.load(I/'profiles.npy') if profiles is None else profiles
    par=np.where(flat[:,:,None],a[:,:,7:14],a[:,:,:7])
    params,flags,tab=shared(par,flat,board)
    if display_cuts is not None:
        tab=shared(display_cuts,flat,board)[2]
    if locked_seam is not None:
        # Keep the left half's previous display contours, including the last
        # column. Only the drawing uses a shared boundary on the right. The
        # contour highlighted on the table uses the independently measured cut.
        col=X//2
        tab[:,col-1,1]=locked_seam
        tab[:,col,3]=locked_seam*np.float32([1,1,1,-1,1,-1,-1])
    assert sorted((board//4).ravel())==list(range(Y*X))
    order=sequence()
    assert len(order)==Y*X
    assert ((info['xy']>0)&(info['xy']<1)).all()
    output=[]
    outline=[]
    if rendered is None:
        atlas=np.zeros((Y*T,X*T,4),'uint8')
    else:
        atlas=cv.imread(str(rendered),cv.IMREAD_UNCHANGED)
    pitch=atlas.shape[1]//X
    assert atlas.shape==(Y*pitch,X*pitch,4)
    preview=np.full((Y*CH+pitch,X*CW+pitch,3),235,'uint8')
    for y,x in order:
        i,k=divmod(int(board[y,x]),4)
        p=params[y,x]
        f=flags[y,x]
        assert f.tolist()==[y==0,x==X-1,y==Y-1,x==0]
        clean=clean_cells[y,x] if clean_cells is not None else locked_seam is not None and x>=X//2
        tile=atlas[y*pitch:(y+1)*pitch,x*pitch:(x+1)*pitch]
        if rendered is None:
            tile[:]=make_sprite(i,k,p,f,tab[y,x],photos.get(i),clean)
        patch=preview[y*CH:y*CH+pitch,x*CW:x*CW+pitch]
        alpha=tile[:,:,3:4].astype('f')/255
        patch[:]=tile[:,:,:3]*alpha+patch*(1-alpha)
        z=info['poses'][i]
        angle=float(z[2]+k*np.pi/2)
        uv=info['xy'][i]
        output.append([i,x,y,round(float(uv[0]),7),round(float(uv[1]),7),round(angle,5),int(quality[y,x])])
        # Outline in the unrectified, cropped table photo, in normalized coordinates.
        co=np.vstack([contour(p[j],f[j],j)[::3] for j in range(4)])
        c,s=np.cos(angle),np.sin(angle)
        src=project(co@np.array([[c,s],[-s,c]])/3+z[:2]/2,B)
        outline.append(np.round((src-[0,870])/[4080,2160],6).tolist())
    top,left=(pitch-CH)//2,(pitch-CW)//2
    save(R/'assembly.jpg',preview[top:top+Y*CH,left:left+X*CW],.52)
    if rendered is None:
        Image.fromarray(cv.cvtColor(atlas,cv.COLOR_BGRA2RGBA)).save(WEB/'pieces.webp',quality=88,method=4)
    else:
        shutil.copyfile(rendered,WEB/'pieces.webp')
    payload=dict(cols=X,rows=Y,pitch=pitch,cell=[CW,CH],mode=mode,pieces=output)
    dump(R/'assembly.json',payload)
    (WEB/'puzzle.js').write_text('window.PUZZLE='+json.dumps(payload,separators=(',',':'))+';\n')
    (WEB/'outlines.js').write_text('window.OUTLINES='+json.dumps(outline,separators=(',',':'))+';\n')
    print(len(output),'pieces',mode,'confidence',np.unique(quality,return_counts=True))

if __name__=='__main__':
    board=np.load(R/'blind.npy')
    export(board,np.load(I/'flat.npy'),np.zeros((Y,X),int),'blind')
