"""Report direct-only and symmetry-assisted scores for the same assembled boards."""
from ornament_report import reference, evaluate, K, AREAS
from ornament import get_atlas, assemble, R, N, dump
from realign import I, RUN, grid_image, cv
import numpy as np
import json

def extended_reference():
    # Replay the source selection from symmetry.py. Only the originally
    # unmasked image can serve as a donor, never a previous reconstruction.
    observed = cv.imread(str(I / 'box_mask.png'), cv.IMREAD_GRAYSCALE)
    h, w = observed.shape
    supported = observed.copy()
    for code in (1, 0, -1):
        transform = np.load(I / f'sym_{code}.npy')
        donor = cv.warpPerspective(cv.flip(observed, code), transform, (w, h))
        supported[donor > 200] = 255
    # Keep the same exclusion around the photo boundary as the direct score.
    supported[[0, -1], :] = supported[:, [0, -1]] = 0
    grid = np.load(RUN / 'lattice.npy')
    valid = grid_image(grid, supported, K) > 250
    valid = cv.erode(valid.astype('uint8'), np.ones((27, 27), 'uint8')).astype(bool)
    restored = cv.imread(str(I / 'complete_reference.jpg'))
    assert restored.shape[:2] == observed.shape
    # Compare original pixels outside the lettering to avoid introducing
    # a second JPEG encoding into the direct observation.
    original = cv.imread(str(I / 'box_rect.jpg'))
    model = np.where(observed[:, :, None] > 0, original, restored)
    return grid_image(grid, model, K), valid

def main():
    ref, visible = reference()
    full_ref, valid = extended_reference()
    assert not (visible & ~valid).any()
    added = valid & ~visible
    np.savez_compressed(I / 'overall_masks.npz', direct=visible, added=added)
    entire = np.ones(N, dtype=bool)
    report = {
        "visiblePixels": int(visible.sum()),
        "totalPixels": int(visible.size),
        "coveragePercent": round(100 * float(visible.mean()), 2),
    }
    expanded = report['withSymmetry'] = {
        'coveragePercent': round(100 * float(valid.mean()), 2),
        'additionalPixels': int(added.sum()),
        'excludedPixels': int((~valid).sum()),
    }
    aligned=bool(np.load(R/'final.npz').get('aligned',False))
    if aligned:
        from alignment_base import FROZEN, ARCHIVE, atlas0
        for field,value in [('valid',valid),('ref',full_ref),('visible',visible),('direct',ref)]:
            assert np.array_equal(value,FROZEN[field]), f'Changed evaluation input: {field}'
        if bool(np.load(R/'final.npz').get('corner',False)):
            from corner import PREV as ARCHIVE,oldatlas as atlas0
        prior=json.loads((ARCHIVE/'overall.json').read_text())
    else:
        region_scores = json.loads((R / 'ornament.json').read_text())
    for name, archived in [('before', True), ('after', False)]:
        atlas=atlas0() if archived and aligned else get_atlas(archived)
        picture = assemble(atlas, K)
        # Correlate all eligible pixels at once. No averaging of regions.
        result = evaluate(picture, ref, visible, entire)
        assert result['pixels'] == report['visiblePixels']
        if not aligned:
            for key in ('top', 'bottom', 'frame'):
                assert evaluate(picture, ref, visible, AREAS[key]) == region_scores[key][name]
        report[name] = result
        expanded[name] = evaluate(picture, full_ref, valid, entire)
        assert expanded[name]['pixels'] == report['visiblePixels'] + expanded['additionalPixels']
    if aligned:
        assert report['before']==prior['after']
        assert expanded['before']==prior['withSymmetry']['after']
    dump(R / 'overall.json', report)
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
