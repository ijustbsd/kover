from pathlib import Path
import cv2 as cv
import numpy as np
import json

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / 'analysis'
I, P, R, WEB = WORK/'intermediate', WORK/'pieces', WORK/'results', ROOT/'docs'/'assets'
cv.setNumThreads(4)

def photo(n, scale=1):
    flags = {1:cv.IMREAD_COLOR, 2:cv.IMREAD_REDUCED_COLOR_2, 4:cv.IMREAD_REDUCED_COLOR_4, 8:cv.IMREAD_REDUCED_COLOR_8}
    path = ROOT/'photos'/f'20261220_14{n}.jpg'
    b = cv.imread(str(path), flags[scale] | cv.IMREAD_IGNORE_ORIENTATION)
    assert b is not None, path
    return cv.rotate(b, cv.ROTATE_90_CLOCKWISE) if b.shape[0] > b.shape[1] else b

def save(path, a, scale=1, q=93):
    if scale != 1:
        a=cv.resize(a,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
    args=[cv.IMWRITE_JPEG_QUALITY,q] if path.suffix=='.jpg' else []
    assert cv.imwrite(str(path), a, args)

def project(xy,H):
    return cv.perspectiveTransform(np.float32(xy).reshape(-1,1,2),np.float64(H)).reshape(-1,2)

def dump(path,d):
    path.write_text(json.dumps(d,ensure_ascii=False,indent=1, default=lambda v:v.tolist())+'\n')
