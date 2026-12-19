"""Read the five photographed grids. Each row is the same digit written ten times."""
from pathlib import Path
import cv2
import numpy as np
from vision import threshold, normalize

ROOT = Path(__file__).resolve().parent
# Each tuple selects the handwriting only (left, top, right, bottom).
REGIONS = [(20,50,710,750), (20,55,645,800), (140,305,650,840),
           (55,30,525,630), (85,75,720,765)]


def read_sheet(page):
    gray = cv2.imdecode(np.fromfile(ROOT/'sheets'/f'{page}.jpg', np.uint8), 0)
    left, top, right, bottom = REGIONS[page-1]
    mask = threshold(gray[top:bottom, left:right])
    _, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
    # The 100 largest ink components are the digits. Inspect the grid after cropping.
    keep = sorted(range(1, len(stats)), key=lambda i: -int(stats[i, 4]))[:100]
    if len(keep) != 100:
        raise ValueError(f'Sheet {page} needs review')
    def center(i):
        x, y, w, h, _ = stats[i]
        return x+w/2, y+h/2

    # Sheet 3 has sloping rows but straight columns. Read each column top to bottom.
    if page == 3:
        keep.sort(key=lambda i: center(i)[0])
        cols = [sorted(keep[k:k+10], key=lambda i: center(i)[1]) for k in range(0,100,10)]
        rows = list(zip(*cols))
    else:
        slope = 0.08 if page == 4 else 0
        keep.sort(key=lambda i: center(i)[1] + slope*center(i)[0])
        rows = [sorted(keep[k:k+10], key=lambda i: center(i)[0]) for k in range(0,100,10)]

    images, boxes = [], []
    for row in rows:
        for i in row:
            x, y, w, h, _ = stats[i]
            part = (ids[y:y+h, x:x+w] == i).astype('uint8') * 255
            images.append(normalize(part))
            boxes.append((x+left,y+top,w,h))
    return np.stack(images), np.asarray(boxes)


# Numbers refer to source photos, not person IDs. Keep a complete photo for testing.
TRAIN_PAGES = [1, 2, 3, 4]
TEST_PAGES = [5]


def build():
    data = dict(np.load(ROOT/'base_data.npz'))
    # page 0 means MADBase. Each new sample carries its source photo and box.
    for part in ('train', 'validation', 'test'):
        n = len(data[part+'_y'])
        data[part+'_page'] = np.zeros(n, dtype=np.uint8)
        data[part+'_box'] = np.zeros((n, 4), dtype=np.int16)
    seen = {im.tobytes() for part in ('train','validation','test') for im in data[part+'_x']}
    for page in TRAIN_PAGES + TEST_PAGES:
        x, boxes = read_sheet(page)
        y = np.repeat(np.arange(10), 10)
        part = 'train' if page in TRAIN_PAGES else 'test'
        for im in x:
            if im.tobytes() in seen:
                raise ValueError(f'Check duplicate on sheet {page}')
            seen.add(im.tobytes())
        for suffix, values in [('x',x), ('y',y), ('page',np.full(100,page,np.uint8)),
                               ('box',boxes.astype(np.int16))]:
            key = part+'_'+suffix
            data[key] = np.concatenate([data[key], values])
    for part in ('train','validation','test'):
        print(part, len(data[part+'_y']), 'team', np.count_nonzero(data[part+'_page']))
    np.savez_compressed(ROOT/'combined.npz', **data)


if __name__ == '__main__':
    build()
