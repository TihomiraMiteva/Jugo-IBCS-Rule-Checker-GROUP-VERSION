"""Compare detectors by class name on identical held-out images."""
import argparse
import json
import time
import hashlib
from pathlib import Path

import torch
import numpy as np
import yaml
from PIL import Image
from ultralytics import YOLO


def iou(a, b):
    x1, y1, x2, y2 = a
    u1, v1, u2, v2 = b
    intersection = max(0, min(x2, u2)-max(x1, u1)) * max(0, min(y2, v2)-max(y1, v1))
    return intersection / max(1, (x2-x1)*(y2-y1)+(u2-u1)*(v2-v1)-intersection)


def scores(counts):
    tp, fp, fn = (sum(c[k] for c in counts.values()) for k in ['tp', 'fp', 'fn'])
    return dict(tp=tp, fp=fp, fn=fn, precision=tp/max(1, tp+fp), recall=tp/max(1, tp+fn), f1=2*tp/max(1, 2*tp+fp+fn))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    config = yaml.safe_load(args.data.read_text(encoding='utf-8'))
    root = Path(config['path'])
    names = config['names']
    images = [root / line.strip() for line in (root / config['test']).read_text().splitlines() if line.strip()]
    shared = sorted(set(YOLO(str(args.previous)).names.values()) & set(YOLO(str(args.candidate)).names.values()))
    reports = []
    for label, weights in [('previous', args.previous), ('candidate', args.candidate)]:
        model = YOLO(str(weights))
        counts = {name: dict(tp=0, fp=0, fn=0) for name in names}
        clean, false_clean = 0, 0
        start = time.time()
        samples = []
        for index, image_path in enumerate(images):
            with Image.open(image_path) as image:
                width, height = image.size
            truth, seen = [], set()
            for line in (root / 'labels' / image_path.with_suffix('.txt').name).read_text().splitlines():
                cls, x, y, w, h = map(float, line.split())
                identity = tuple(np.float32(v) for v in (cls, x, y, w, h))
                if identity in seen:
                    continue
                seen.add(identity)
                truth.append((names[int(cls)], [(x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height]))
            result = model.predict(str(image_path), imgsz=512, conf=.3, device='cpu', verbose=False)[0]
            predicted = [(result.names[int(b.cls[0])], b.xyxy[0].tolist(), float(b.conf[0])) for b in result.boxes]
            used = set()
            for cls, box, confidence in sorted(predicted, key=lambda p: -p[2]):
                if cls not in counts:
                    continue
                best_iou, best_index = max(((iou(box, truth_box), j) for j, (truth_cls, truth_box) in enumerate(truth) if truth_cls == cls and j not in used), default=(0, -1))
                if best_iou >= .5:
                    counts[cls]['tp'] += 1
                    used.add(best_index)
                else:
                    counts[cls]['fp'] += 1
            for j, (cls, _) in enumerate(truth):
                if j not in used:
                    counts[cls]['fn'] += 1
            if not truth:
                clean += 1
                false_clean += bool(predicted)
            if label == 'candidate' and len(samples) < 14 and predicted:
                samples.append(dict(image=image_path.name, predictions=[dict(cls=c, box=b, confidence=s) for c, b, s in predicted]))
            if (index+1) % 100 == 0:
                print(json.dumps(dict(model=label, evaluated=index+1, total=len(images))), flush=True)
        report = dict(model=label, weights=str(weights), images=len(images), confidence=.3, matching_iou=.5,
                      overall=scores(counts), shared_classes=scores({k: counts[k] for k in shared}),
                      per_class={k: {**v, **scores({k: v})} for k, v in counts.items()},
                      negative_images=clean, negative_images_with_detections=false_clean,
                      seconds=round(time.time()-start), samples=samples)
        reports.append(report)
    payload = dict(shared_class_names=shared, results=reports,
                   candidate_sha256=hashlib.sha256(args.candidate.read_bytes()).hexdigest(),
                   test_data_sha256=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),
                   limitation='Fine-tuning holdouts grouped by known chart identity. Ancestor weights may have seen some source images. These scores do not establish accuracy on unseen real websites.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(json.dumps({r['model']: r['overall'] for r in reports}, indent=2), flush=True)


if __name__ == '__main__':
    main()
