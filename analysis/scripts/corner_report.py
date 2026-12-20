"""Compare actual website atlases on the same crop and the frozen box masks."""
import json

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

from corner import (B0, CELL, CH, CW, FROZEN, K, N, PREV, R, RIM, X, Y,
                    assemble, dump, evaluate, expand, get_atlas, oldatlas)
from corner_match import TR
from ornament_report import font


def montage(pictures):
    width, height = 17 * CW, 9 * CH // 2
    margin, heading = 22, 59
    canvas = Image.new('RGB', (width + margin * 2, 2 * (height + heading) + margin), '#f8f5ee')
    draw = ImageDraw.Draw(canvas)
    for index, (label, pic) in enumerate(zip(('До', 'После'), pictures)):
        y = index * (height + heading)
        draw.text((margin, y + 12), label, font=font(29), fill='#812731')
        crop = pic[:height, -width:]
        canvas.paste(Image.fromarray(cv.cvtColor(crop, cv.COLOR_BGR2RGB)), (margin, y + heading))
    canvas.save(R / 'corner.jpg', quality=96, subsampling=0)


def band_jumps(pic):
    # Along the two outer runs of the pattern. A proxy for visual continuity
    # at nominal cell boundaries, not a measurement of physical tab fit.
    blur = cv.GaussianBlur(pic.astype('f'), (0, 0), 3)
    top = [blur[:2 * CH, x * CW - 5] - blur[:2 * CH, x * CW + 4]
           for x in range(-16, 0)]
    right = [blur[y * CH - 5, -2 * CW:] - blur[y * CH + 4, -2 * CW:]
             for y in range(1, 7)]

    def mae(samples):
        return round(float(np.abs(np.concatenate(samples)).mean()), 3)

    return dict(top=mae(top), right=mae(right), combined=mae(top + right))


def changes(board, mask):
    moved = board // 4 != B0 // 4
    turned_in_place = ~moved & (board != B0)
    return dict(cells=int(mask.sum()), changed=int(sum(mask & (board != B0))),
                moved=int(sum(mask & moved)), onlyTurned=int(sum(mask & turned_in_place)))


def measure(pic):
    small = cv.resize(pic, (X * K, Y * K), interpolation=cv.INTER_AREA)
    return dict(direct=evaluate(small, FROZEN['direct'], FROZEN['visible'], TR),
                withSymmetry=evaluate(small, FROZEN['ref'], FROZEN['valid'], TR),
                bandJump=band_jumps(pic))


def main():
    with np.load(R / 'final.npz') as current:
        assert current.get('corner', False), 'Run corner_export.py first'
        board = current['board'].ravel()
    assert np.array_equal(np.sort(board // 4), CELL)

    def coordinates(directory, tokens):
        pieces = json.loads((directory / 'assembly.json').read_text())['pieces']
        assert len(pieces) == N
        assert all(tokens[y * X + x] // 4 == i for i, x, y, *_ in pieces)
        return {p[0]: p[3:5] for p in pieces}

    previous = coordinates(PREV, B0)
    assert len(previous) == N and previous == coordinates(R, board)
    before = assemble(oldatlas(), None)
    after = assemble(get_atlas(False), None)
    corner = dict(rows=[1, 7], columns=[24, 40], **changes(board, TR),
                  totalPixels=int(TR.sum()) * K * K,
                  outerRimPixelsWithSymmetry=int((expand(TR & RIM) & FROZEN['valid']).sum()),
                  bandJumpMethod='Mean absolute RGB difference (0–255), Gaussian sigma 3 px, '
                                 'samples 4.5 px either side of nominal cell boundaries '
                                 'along rows 1–2 and columns 39–40 in this region.',
                  before=measure(before), after=measure(after))
    report = dict(whole=changes(board, np.ones(N, bool)), unchangedTableCoordinates=N,
                  topRight=corner)
    montage([before, after])
    dump(R / 'corner.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
