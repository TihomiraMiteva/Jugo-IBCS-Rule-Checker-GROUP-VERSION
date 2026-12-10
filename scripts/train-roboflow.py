"""Fine-tune locally on an audited Roboflow export; never spends cloud credits."""
import argparse
import json
import os
import time
from pathlib import Path
import numpy as np


def json_number(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f'Cannot serialize {type(value).__name__}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('YOLO_CONFIG_DIR', str(output / '.runtime'))
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(args.threads)
    start = time.time()
    status_path = output / 'status.json'

    def status(phase, **extra):
        value = dict(phase=phase, elapsed_seconds=round(time.time()-start), **extra)
        temporary = status_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
        temporary.replace(status_path)

    batch_progress = {'epoch': -1, 'batch': 0}

    def batch_end(trainer):
        if batch_progress['epoch'] != trainer.epoch:
            batch_progress.update(epoch=trainer.epoch, batch=0)
        batch_progress['batch'] += 1
        if batch_progress['batch'] % 25 == 0:
            status('training', epoch=trainer.epoch+1, epochs=trainer.epochs,
                   batch=batch_progress['batch'], batches=len(trainer.train_loader))

    def epoch_end(trainer):
        status('training', completed_epoch=trainer.epoch+1, epochs=trainer.epochs,
               metrics={k: float(v) for k, v in trainer.metrics.items()})

    try:
        model = YOLO(str(args.weights))
        model.add_callback('on_train_batch_end', batch_end)
        model.add_callback('on_fit_epoch_end', epoch_end)
        status('starting', epochs=args.epochs, parent_weights=str(args.weights.resolve()))
        model.train(data=str(args.data.resolve()), epochs=args.epochs, imgsz=512,
                    batch=8, nbs=8, optimizer='AdamW', lr0=.001,
                    device='cpu', workers=0, patience=5, cache=False,
                    project=str(output), name='training', exist_ok=False,
                    plots=False, amp=False, seed=1726, deterministic=True,
                    hsv_h=0, hsv_s=.1, hsv_v=.1, degrees=0, translate=.05,
                    scale=.15, shear=0, perspective=0, flipud=0, fliplr=0,
                    mosaic=0, mixup=0, auto_augment=None, erasing=0,
                    resume=args.resume)
        best = model.trainer.best
        trained = YOLO(str(best))
        status('evaluating_test', best_weights=str(best))
        metrics = trained.val(data=str(args.data.resolve()), split='test',
                              imgsz=512, batch=8, device='cpu', workers=0,
                              plots=False, project=str(output), name='test')
        report = dict(parent_weights=str(args.weights.resolve()), best_weights=str(best),
                      classes=trained.names, epochs_completed=model.trainer.epoch+1,
                      requested_epochs=args.epochs, resolution=512,
                      seconds=round(time.time()-start),
                      test_metrics={k: float(v) for k, v in metrics.results_dict.items()},
                      test_per_class=metrics.summary(),
                      dataset_audit=json.loads((args.data.parent / 'audit.json').read_text(encoding='utf-8')))
        (output / 'training-report.json').write_text(json.dumps(report, indent=2, default=json_number), encoding='utf-8')
        status('complete', best_weights=str(best), test_metrics=report['test_metrics'])
        print(json.dumps(report, indent=2, default=json_number), flush=True)
    except Exception as exc:
        status('failed', error=type(exc).__name__ + ': ' + str(exc))
        raise


if __name__ == '__main__':
    main()
