from rim import *
a=np.load(I/'profiles.npy')
score=rank(a,np.load(I/'rim_features.npy'))
flags=np.load(I/'flat.npy')
ix=np.flatnonzero(flags.ravel())
panel(ix[np.argsort(-score.ravel()[ix])][-50:],'last')
ids=[464,518,702,820,77,573,626,880,756,364,798,861,867,703,874,716]
ids+=list(np.argsort(-np.max(score+np.roll(score,-1,axis=1),axis=1))[:8])
panel(np.array(ids)*4,'corners',6)
print(np.flatnonzero(flags.sum(1)==2))
print(np.flatnonzero(flags.ravel()))
