from corner_match import *
def show():
    f,ims=cuts()
    for l in range(1,4):
        src=np.hstack([v[l,l:-l] for v in SIDELIST])
        rot=np.hstack([np.full_like(v[l,l:-l],k) for k,v in enumerate(SIDELIST)])
        t=ortho(B0[src],rot)
        save(HERE/f'row{l}.jpg',mosaic(t,ims,[f'{s} #{a//4}/{a%4}' for s,a in zip(src,t)],12,.524))
    for n in range(1):
        b=np.load(HERE/'boards.npy')[n]
        cs=CELL[TR&(ROW<5)]
        save(HERE/f'layout{n}.jpg',mosaic(b[cs],ims,[f'{s} #{a//4}/{a%4}' for s,a in zip(cs,b[cs])],17,.458))
    print('refs',GRID[:7,23:].astype(int)[:,:,1])
if __name__=='__main__':show()
