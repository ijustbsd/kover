"""Annotate observed gold-and-black outer wave pieces. The quarter turn places
the red band above the wave in the measured photographs."""
from corner_match import *
LABELS="""149/0 557/0 907/2 334/1 622/3 763/3 178/0 517/1 24/0 566/1
146/3 93/1 393/3 1/3 156/0 0/3 592/1 689/3 347/3 3/1 532/1 70/0 134/3 623/0 745/3 4/2
356/1 490/0 269/0 352/0 770/0 249/3 519/3 92/2 342/1 53/3 411/3
64/0 968/2 578/1 285/3 368/0 516/3 366/1 220/3 733/1 7/2 32/2 316/2 8/0
498/2 109/3 463/2 376/1 162/0 315/3 44/0 144/2 171/2 155/3
36/2 585/2 115/3 83/3 878/2 52/1 876/2 29/2 84/3 28/1 710/2 199/2
545/1 139/0 817/0 215/3 223/0 426/1 324/1 271/2 405/1 303/3 497/2 479/0 30/0 163/0 108/2 229/2 50/2 313/2 355/0 461/0 618/1 260/3 494/0 250/0 67/3 641/2 123/1 46/0 169/3 206/1 56/1 627/2 179/3"""
def marked():
    a=np.array([s.split('/') for s in LABELS.split()],int)
    return a[:,0],a[:,1]
if __name__=='__main__':
    ids,k=marked()
    print('labels',len(ids))
    z=np.load(HERE/'wave.npy')
    f,ims=cuts()
    save(HERE/'marked.jpg',mosaic(ids*4+k,ims,[f'{i}/{u} {POS[i]}' for i,u in zip(ids,k)],12,.456))
    a=CELL[~np.isin(CELL,np.r_[RING,ids])]
    # Show all other candidates with extensive gold weave and red dots.
    p=np.load(HERE/'photographs.npy')[a,19:45,19:45]
    strength=p[:,:,:,2].mean((1,2))
    jj=np.argsort(-strength)[:140]
    keys=a[jj]
    save(HERE/'more.jpg',mosaic(4*keys+z[keys].argmax(1),ims,[f'{i} {POS[i]}' for i in keys],14,.426))
