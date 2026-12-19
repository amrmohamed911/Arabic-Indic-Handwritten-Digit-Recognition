"""Report the same unseen images and whole-number trials for both models."""
import json
from time import perf_counter
from pathlib import Path
import cv2
import numpy as np
from vision import segment, predict

ROOT = Path(__file__).resolve().parent


def sheet_examples():
    """Real rows, followed by illustrative numbers assembled from the same test sheet."""
    page = cv2.imdecode(np.fromfile(ROOT/'sheets/5.jpg', np.uint8), 0)
    with np.load(ROOT/'combined.npz') as data:
        boxes = data['test_box'][data['test_page'] == 5].reshape(10,10,4)
    rows = []
    for d, row in enumerate(boxes):
        x, y, w, h = row.T
        crop = page[y.min()-3:(y+h).max()+3, x.min()-6:(x+w).max()+6]
        rows.append((str(d)*10, crop))
    # Use a fixed seed and raw ink crops. These examples are composites.
    rng = np.random.default_rng(2026)
    samples = []
    for number in ['2026', '0123456789'] + [''.join(map(str,rng.integers(0,10,5))) for _ in range(48)]:
        canvas = np.full((100, len(number)*72), 239, np.uint8)
        for j, d in enumerate(number):
            x, y, w, h = map(int, boxes[int(d), rng.integers(10)])
            top = (100-h)//2
            left = j*72 + (72-w)//2
            canvas[top:top+h, left:left+w] = page[y:y+h, x:x+w]
        samples.append((number, canvas))
    return rows, samples


def classify(model, x):
    return np.concatenate([model(x[i:i+128], training=False).numpy()
                           for i in range(0, len(x), 128)])


def evaluate():
    from train import load_model, MODELS
    rows, samples = sheet_examples()
    with np.load(ROOT/'combined.npz') as data:
        x, y = data['test_x'][..., None].astype('float32')/255, data['test_y']
        real = data['test_page'] > 0
    results = {}
    for name in ('cnn','transfer'):
        model = load_model(name)
        model(x[:10], training=False)
        start = perf_counter()
        probs = classify(model, x)
        ms = (perf_counter()-start)*1000/len(y)
        correct = probs.argmax(1) == y
        losses = -np.log(np.clip(probs[np.arange(len(y)), y], 1e-7, 1))
        metrics = {'ms_per_digit':round(ms, 4), 'bytes':(MODELS/f'{name}.weights.h5').stat().st_size}
        for key, mask in [('MADBase', ~real), ('team', real), ('all', np.ones(len(y), bool))]:
            metrics[key] = {'count':int(mask.sum()), 'correct':int(correct[mask].sum()),
                            'accuracy':float(correct[mask].mean()), 'loss':float(losses[mask].mean())}
        for key, examples in [('rows',rows), ('composites',samples)]:
            predictions = []
            for truth, image in examples:
                crops = segment(image)[2]
                pred = predict(model, crops)[0] if crops else ''
                predictions.append([truth,pred])
            metrics[key] = {'correct':sum(t==p for t,p in predictions),'count':len(predictions),
                            'pairs':predictions}
        results[name] = metrics
        print(name, metrics['all'], metrics['team'], 'rows',metrics['rows']['correct'],
              'composites',metrics['composites']['correct'], flush=True)
    (ROOT/'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')


if __name__ == '__main__':
    evaluate()
