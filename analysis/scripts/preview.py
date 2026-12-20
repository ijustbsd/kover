from common import *
import sys
for n in sys.argv[1:]:
    im=cv.imread(str(R/(n+'.jpg')))
    save(I/(n+'_small.jpg'),im,900/im.shape[1])
