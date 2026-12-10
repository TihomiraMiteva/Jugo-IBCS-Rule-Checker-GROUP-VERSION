"""Regression for provider metrics containing NumPy scalar counts."""
import importlib.util
import json
from pathlib import Path
import numpy as np


def test_training_metrics_can_be_saved_as_json():
    script=Path(__file__).resolve().parents[1]/'scripts/train-roboflow.py'
    spec=importlib.util.spec_from_file_location('local_training_report',script)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report={'test_per_class':[{'Class':'shadow','Images':np.int64(28),'mAP50':np.float32(.24)}],
            'counts':np.array([28,59],dtype=np.int64)}
    saved=json.loads(json.dumps(report,default=module.json_number))
    assert saved['test_per_class'][0]['Images']==28
    assert abs(saved['test_per_class'][0]['mAP50']-.24)<1e-6
    assert saved['counts']==[28,59]
