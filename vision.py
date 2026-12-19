"""OpenCV preprocessing shared by training sheets and the number reader."""
import cv2
import numpy as np


def normalize(mask):
    """Center one digit, preserve its aspect ratio and pad it to 28 x 28."""
    x, y, w, h = cv2.boundingRect(mask)
    ink = mask[y:y+h, x:x+w]
    scale = 60 / max(w, h)
    ink = cv2.resize(ink, (max(1, round(w*scale)), max(1, round(h*scale))))
    ink = cv2.copyMakeBorder(ink, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=0)
    # A thin pen should still be visible after downsampling.
    distance = cv2.distanceTransform((ink > 127).astype('uint8'), cv2.DIST_L2, 5)
    radius = max(0, round(3.7 - float(np.percentile(distance[distance > 0], 90))))
    if radius:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
        ink = cv2.dilate(ink, kernel)
    x, y, w, h = cv2.boundingRect(ink)
    scale = 20 / max(w, h)
    crop = cv2.resize(ink[y:y+h, x:x+w], (max(1, round(w*scale)), max(1, round(h*scale))),
                      interpolation=cv2.INTER_AREA)
    m = cv2.moments(crop)
    h, w = crop.shape
    left = int(np.clip(round(14 - m['m10']/m['m00']), 0, 28-w))
    top = int(np.clip(round(14 - m['m01']/m['m00']), 0, 28-h))
    result = np.zeros((28, 28), np.uint8)
    result[top:top+h, left:left+w] = crop
    return result


def threshold(gray):
    edge = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    if np.median(edge) < 128:
        gray = 255 - gray
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]


def segment(gray):
    """Detect the separated digits of one number. A small dot can be a zero."""
    if gray.size == 0 or int(gray.max()) - int(gray.min()) < 25:
        return np.zeros_like(gray), [], []
    binary = threshold(gray)
    _, ids, stats, _ = cv2.connectedComponentsWithStats(binary)
    height, width = gray.shape
    # Remove specks and page edges before estimating typical handwriting size.
    candidates = []
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area >= 5 and w < .98*width and h < .98*height and w < 5*h:
            candidates.append(i)
    if not candidates:
        return np.zeros_like(gray), [], []
    limit = .07 * np.percentile(stats[candidates, 4], 85)
    keep = [i for i in candidates if stats[i, 4] >= limit]
    keep.sort(key=lambda i: stats[i, 0])
    if len(keep) > 25:
        raise ValueError('Too many marks detected. Crop the image to one line of up to 25 digits.')
    if len(keep) > 1:
        centers = stats[keep, 1] + stats[keep, 3]/2
        if np.ptp(centers) > 1.1 * max(stats[keep, 3]):
            raise ValueError('Multiple lines detected. Crop the image to one handwritten number.')
    clean = np.zeros_like(binary)
    boxes, crops = [], []
    for i in keep:
        x, y, w, h = map(int, stats[i, :4])
        mask = (ids[y:y+h, x:x+w] == i).astype('uint8') * 255
        clean[y:y+h, x:x+w] |= mask
        boxes.append((x,y,w,h))
        crops.append(normalize(mask))
    return clean, boxes, crops


def predict(model, crops):
    x = np.stack(crops).astype('float32')[..., None] / 255
    probabilities = model(x, training=False).numpy()
    # A string preserves leading zeros, including those in phone numbers.
    return ''.join(map(str, probabilities.argmax(1))), probabilities.max(1)
