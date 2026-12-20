from common import *
from sys import argv
def image(name):
    im=cv.imread(str(ROOT/'photos'/name))
    if im.shape[0]>im.shape[1]: im=cv.rotate(im,cv.ROTATE_90_CLOCKWISE)
    return im
if __name__=='__main__':
    im=image(argv[1])
    print(im.shape)
    save(I/'box_view.jpg',im,1600/im.shape[1])
