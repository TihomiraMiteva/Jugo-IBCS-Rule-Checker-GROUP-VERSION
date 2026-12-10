"""Audit a YOLO export and group related charts before making local splits."""
import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import yaml
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    records, parent, exact = [], {}, {}
    polygons_converted = 0
    dropped_zero_area = []
    duplicate_annotations = 0

    def find(key):
        parent.setdefault(key, key)
        if parent[key] != key:
            parent[key] = find(parent[key])
        return parent[key]

    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)

    with ZipFile(args.archive) as archive:
        config = yaml.safe_load(archive.read('data.yaml'))
        names = config['names']
        if isinstance(names, dict):
            names = [names[i] for i in range(len(names))]
        for entry in archive.infolist():
            path = Path(entry.filename)
            if len(path.parts) != 3 or path.parts[1] != 'images':
                continue
            data = archive.read(entry)
            label_name = str(path.parent.parent / 'labels' / (path.stem + '.txt')).replace('\\', '/')
            label = archive.read(label_name).decode('utf-8').strip()
            annotations, normalized, seen = [], [], set()
            for line in label.splitlines():
                values = list(map(float, line.split()))
                if not all(math.isfinite(v) for v in values):
                    raise ValueError(f'Invalid YOLO annotation: {label_name}')
                if len(values) >= 7 and len(values) % 2 == 1:
                    xs, ys = values[1::2], values[2::2]
                    if not all(0 <= v <= 1 for v in xs + ys):
                        raise ValueError(f'Invalid polygon: {label_name}')
                    values = [values[0], (min(xs)+max(xs))/2, (min(ys)+max(ys))/2, max(xs)-min(xs), max(ys)-min(ys)]
                    polygons_converted += 1
                if len(values) != 5:
                    raise ValueError(f'Invalid YOLO annotation: {label_name}')
                cls, x, y, w, h = values
                if 0 <= cls < len(names) and cls == int(cls) and (w == 0 or h == 0):
                    dropped_zero_area.append(dict(file=label_name, annotation=line))
                    continue
                if cls != int(cls) or not 0 <= cls < len(names) or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1.001 and 0 < h <= 1.001):
                    raise ValueError(f'Out-of-range YOLO annotation: {label_name}')
                identity = tuple(np.float32(v) for v in values)
                if identity in seen:
                    duplicate_annotations += 1
                    continue
                seen.add(identity)
                annotations.append(int(cls))
                normalized.append(' '.join([str(int(cls))] + [f'{v:.10f}' for v in values[1:]]))
            stem = path.stem.split('.rf.')[0]
            pair = re.match(r'gen[_-](\d+)', stem)
            key = 'gen:' + pair.group(1).lstrip('0') if pair else 'source:' + re.sub(r'(?:_png|_jpg|_jpeg)+$', '', stem)
            digest = hashlib.sha256(data).hexdigest()
            find(key)
            if digest in exact:
                union(key, exact[digest])
            exact[digest] = key
            image_path = dest / 'images' / path.name
            image_path.parent.mkdir(exist_ok=True)
            image_path.write_bytes(data)
            label_path = dest / 'labels' / (path.stem + '.txt')
            label_path.parent.mkdir(exist_ok=True)
            label_path.write_text('\n'.join(normalized) + ('\n' if normalized else ''), encoding='utf-8')
            records.append(dict(image=path.name, original_split=path.parts[0], key=key, sha256=digest, classes=annotations))

    groups, original_groups = defaultdict(list), defaultdict(set)
    for row in records:
        row['group'] = find(row['key'])
        groups[row['group']].append(row)
        original_groups[row['group']].add(row['original_split'])
    counts = {}
    for split in ['train', 'val', 'test']:
        selected = []
        for group, rows in groups.items():
            bucket = int(hashlib.sha256(('roboflow-v4:' + group).encode()).hexdigest()[:8], 16) % 10
            group_split = 'train' if bucket < 8 else 'val' if bucket == 8 else 'test'
            if group_split == split:
                for row in rows:
                    row['split'] = split
                    selected.append(row)
        (dest / f'{split}.txt').write_text(''.join(f'./images/{r["image"]}\n' for r in selected), encoding='utf-8')
        counts[split] = dict(images=len(selected), negative_images=sum(not r['classes'] for r in selected),
                             objects=dict(Counter(names[c] for r in selected for c in r['classes'])))
        if not selected or any(counts[split]['objects'].get(name, 0) == 0 for name in names):
            raise ValueError(f'{split} does not cover every class; inspect the audit before training.')
    local_config = dict(path=str(dest), train='train.txt', val='val.txt', test='test.txt', names=names)
    (dest / 'data.yaml').write_text(yaml.safe_dump(local_config, sort_keys=False), encoding='utf-8')
    audit = dict(source=config.get('roboflow'), images=len(records), classes=names,
                 annotations=sum(len(r['classes']) for r in records), splits=counts,
                 groups=len(groups), unique_image_hashes=len(exact), polygons_converted_to_boxes=polygons_converted,
                 dropped_zero_area_annotations=dropped_zero_area,
                 duplicate_annotation_rows_removed=duplicate_annotations,
                 original_groups_crossing_splits=sum(len(s) > 1 for s in original_groups.values()),
                 split_method='SHA256(roboflow-v4:group) modulo 10: 0-7 train, 8 val, 9 test. Synthetic gen IDs, repeated source names and byte-identical images stay together.',
                 limitations='Related charts without recognizable source names or exact byte matches may still overlap. Ancestor model exposure to this dataset has not been audited; these are fine-tuning holdouts, not a fully independent benchmark.')
    (dest / 'manifest.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    (dest / 'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == '__main__':
    main()
