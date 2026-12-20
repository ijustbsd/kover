"""Inspect photograph candidates around the small rosette."""
from corner_render import *
b=np.load(HERE/'refined.npy')[3]
where=np.argsort(b//4)
a=np.load(HERE/'print_loss.npy')
flow=[110,111,150,151]
def inventory():
    p,ims=sources()
    z=np.arange(4000)
    row=[]
    for c in flow:
        ids=z[(a[:,c]>0)&(z%2==b[c]%2)]
        ids=ids[np.argsort(a[ids,c])[:15]]
        alt=z[(a[:,c]>0)&((ROW[where[z//4]]<=3)|(ROW[where[z//4]]>=21)|(COL[where[z//4]]<=3)|(COL[where[z//4]]>=36))&(z%2==b[c]%2)]
        alt=alt[np.argsort(a[alt,c])[:12]]
        row.extend([B0[c],b[c],ortho(b[c],2),*ids,*alt])
    save(HERE/'flower.jpg',mosaic(row,ims,[f'{t//4}/{t%4}  {where[t//4]}' for t in row],15,.45))

def petal():
    p,ims=sources()
    mask=(ROW[where]<=3)|(ROW[where]>=21)|(COL[where]<=3)|(COL[where]>=36)
    mask&=(ROW[where]>=2)&(ROW[where]<=22)&(COL[where]>=2)&(COL[where]<=37)
    row=b[sorted(where[mask])]
    save(HERE/'flower_all.jpg',mosaic(row,ims,[f'{t//4}/{t%4}  {where[t//4]}' for t in row],15,.415))
def focus():
    p,ims=sources()
    ids=[964,391,956,832,74,916,301,76,760,245,436,133,579,136,687,208,234,930,829,922,721,786,263,551]
    row=[ortho(b[where[i]],k) for k in [0,2] for i in ids]
    save(HERE/'flower_focus.jpg',mosaic(row,ims,[f'{t//4}/{t%4}  {where[t//4]}' for t in row],8,.75))
def panel(t,i,j,original):
    assert np.array_equal(np.sort(t//4),CELL)
    assert np.array_equal(t[RIM],b[RIM])
    atlas,problem=recreate(t)
    img=assemble(atlas,None)
    print(i,j,'additional conflicts',CELL[problem&~original],
          'scores',scorepic(assemble(atlas,K)),flush=True)
    return img[CH*2:CH*4,29*CW:33*CW]

def variants(original):
    arr=[]
    for i,j in [(930,832),(916,832),(930,829),(964,832),(916,829),(956,832)]:
        t=b.copy()
        t[where[i]],t[where[j]],t[110],t[111],t[151]=4*436,4*245+1,i*4+(2 if i in (964,930) else 0),j*4+3,4*964
        if i==964:t[151]=4*436+2
        arr.append(panel(t,i,j,original))
    save(HERE/'flower_variants.jpg',sheet(arr,2),2)
def inspect_target():
    img=cv.resize(FROZEN["ref"],(X*CW,Y*CH))
    a=assemble(oldatlas(),None)
    save(HERE/'flower_comparison.jpg',np.vstack([p[20*CH:23*CH,6*CW:28*CW] for p in [img,a]]))
def local(original):
    arr=[]
    for i,j in [(133,263),(922,263),(234,263),(786,263),(916,263),(760,263)]:
        t=b.copy()
        t[where[i]],t[where[j]],t[110],t[111],t[151]=4*436+2,4*245+3,i*4+(2 if i in (786,133,760) else 0),j*4+3,4*964
        arr.append(panel(t,i,j,original))
    save(HERE/'flower_local.jpg',sheet(arr,2),2)
if __name__=='__main__':
    inventory()
    petal()
    focus()
    inspect_target()
    original=collect(b)[-1]
    variants(original)
    local(original)
