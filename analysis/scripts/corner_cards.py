from corner import *
f,photos=cuts()
pos=np.argsort(B0//4)
ids=np.arange(N)
for j,ind in enumerate(np.array_split(ids[~RIM[pos]],3)):
    save(HERE/f'other{j}.jpg',mosaic(ind*4,photos,ind,20,.317))
ids=np.hstack([v[0,:-1] for v in SIDELIST])
save(HERE/'raw.jpg',mosaic(B0[ids]//4*4,photos,B0[ids]//4,12,.545))
np.set_printoptions(linewidth=180)
print('p0 widths')
print(np.round(f['profiles'][B0[ids]//4,0,0].reshape(-1,9),1))
