"""Install evaluated weights atomically, retaining the previous model for rollback."""
import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--comparison', type=Path, required=True)
    parser.add_argument('--target', type=Path, action='append', required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding='utf-8'))
    comparison = json.loads(args.comparison.read_text(encoding='utf-8'))
    before, after = comparison['results']
    if after['overall']['f1'] <= before['overall']['f1']:
        raise SystemExit('Candidate did not improve overall held-out F1; previous model remains active. Review comparison before deployment.')
    if after['shared_classes']['f1'] < before['shared_classes']['f1'] - .03:
        raise SystemExit('Shared-class F1 regressed by more than 3 percentage points; previous model remains active. Review comparison before deployment.')
    best = Path(report['best_weights'])
    names = list(YOLO(str(best)).names.values())
    expected = report['dataset_audit']['classes']
    violation_classes={'3d_effect','colored_background','frame','gridlines','shadow'}
    if names != expected or not all(after['per_class'][name]['tp'] > 0 for name in violation_classes):
        raise SystemExit('Candidate violation-class coverage does not pass deployment checks.')
    weak_classes=[name for name in names if after['per_class'][name]['recall'] < .25]
    weak_detail=' Low held-out recall at confidence 0.30: ' + '; '.join(f'{name}: {after["per_class"][name]["tp"]}/{after["per_class"][name]["tp"]+after["per_class"][name]["fn"]} annotated objects found' for name in weak_classes) + '. OCR remains the fallback for direct-label context.' if weak_classes else ''
    digest = hashlib.sha256(best.read_bytes()).hexdigest()
    installed = []
    for target in args.target:
        models = target / 'models'
        models.mkdir(parents=True, exist_ok=True)
        temporary = models / 'roboflow-v4.pt.tmp'
        shutil.copy2(best, temporary)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != digest:
            raise RuntimeError('Model checksum verification failed.')
        temporary.replace(models / 'roboflow-v4.pt')
        published_report = {**report, 'parent_weights': Path(report['parent_weights']).name, 'best_weights': 'roboflow-v4.pt'}
        published_comparison = {**comparison, 'results': [{**entry, 'weights': Path(entry['weights']).name} for entry in comparison['results']]}
        (models / 'roboflow-v4-training.json').write_text(json.dumps(published_report, indent=2), encoding='utf-8')
        (models / 'roboflow-v4-comparison.json').write_text(json.dumps(published_comparison, indent=2), encoding='utf-8')
        metadata = dict(weights='roboflow-v4.pt', classes=names, weak_classes=weak_classes, sha256=digest,
                        installed_at=datetime.now(timezone.utc).isoformat(), dataset_version=4,
                        resolution=512, epochs=report['epochs_completed'],
                        note='Fine-tuned locally on annotated Roboflow v4 data. Findings need review.',
                        limitations='Fine-tuning holdouts contain generated charts. Related chart IDs were grouped, but ancestor model exposure and other near duplicates have not been fully audited. Accuracy on unseen real websites is not established.' + weak_detail,
                        training_report='roboflow-v4-training.json', comparison_report='roboflow-v4-comparison.json')
        config_temp = models / 'active-model.json.tmp'
        config_temp.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        config_temp.replace(models / 'active-model.json')
        installed.append(str(target.resolve()))
    print(json.dumps(dict(installed=installed, sha256=digest, previous=before['overall'], candidate=after['overall']), indent=2))


if __name__ == '__main__':
    main()
