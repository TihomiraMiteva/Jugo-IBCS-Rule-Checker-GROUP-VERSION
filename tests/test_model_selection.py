import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pipeline


def test_registered_model_replaces_pilot_and_reports_class_coverage(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, 'ROOT', tmp_path)
    monkeypatch.delenv('IBCS_MODEL_PATH', raising=False)
    monkeypatch.delenv('ROBOFLOW_API_KEY', raising=False)
    models = tmp_path / 'models'
    models.mkdir()
    (models / 'rule-a-quick.pt').write_bytes(b'old')
    (models / 'roboflow-v4.pt').write_bytes(b'new')
    classes = ['3d_effect', 'colored_background', 'data_labels', 'frame', 'gridlines', 'shadow', 'value_axis']
    (models / 'active-model.json').write_text(json.dumps(dict(weights='roboflow-v4.pt', classes=classes)))
    instance = pipeline.Pipeline()
    assert instance.weights == models / 'roboflow-v4.pt'
    assert instance.health()['unsupported_classes'] == []
    assert instance.health()['trained_classes'] == classes


def test_missing_registered_weights_keep_pilot(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, 'ROOT', tmp_path)
    monkeypatch.delenv('IBCS_MODEL_PATH', raising=False)
    monkeypatch.delenv('ROBOFLOW_API_KEY', raising=False)
    models = tmp_path / 'models'
    models.mkdir()
    (models / 'rule-a-quick.pt').write_bytes(b'old')
    (models / 'active-model.json').write_text(json.dumps(dict(weights='missing.pt', classes=['shadow'])))
    instance = pipeline.Pipeline()
    assert instance.weights.name == 'rule-a-quick.pt'
    assert 'shadow' in instance.health()['unsupported_classes']


def test_explicit_weights_override_registered_model(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, 'ROOT', tmp_path)
    monkeypatch.delenv('ROBOFLOW_API_KEY', raising=False)
    models = tmp_path / 'models'
    models.mkdir()
    old = models / 'rule-a-quick.pt'
    old.write_bytes(b'old')
    (models / 'roboflow-v4.pt').write_bytes(b'new')
    (models / 'active-model.json').write_text(json.dumps(dict(weights='roboflow-v4.pt', classes=['shadow'])))
    monkeypatch.setenv('IBCS_MODEL_PATH', str(old))
    instance = pipeline.Pipeline()
    assert instance.weights == old
    assert instance.model_metadata == {}
    assert 'shadow' in instance.health()['unsupported_classes']


def test_running_api_uses_new_registration_without_server_restart(tmp_path, monkeypatch):
    import api
    from fastapi.testclient import TestClient
    monkeypatch.setattr(pipeline, 'ROOT', tmp_path)
    monkeypatch.setattr(api, 'ROOT', tmp_path)
    monkeypatch.delenv('IBCS_MODEL_PATH', raising=False)
    monkeypatch.delenv('ROBOFLOW_API_KEY', raising=False)
    models=tmp_path/'models'
    models.mkdir()
    (models/'rule-a-quick.pt').write_bytes(b'old')
    monkeypatch.setattr(api, 'pipeline', pipeline.Pipeline())
    monkeypatch.setattr(api, '_model_signature', None)
    client=TestClient(api.app,base_url='http://127.0.0.1:8765')
    assert client.get('/health').json()['model_id']=='rule-a-quick.pt'
    (models/'roboflow-v4.pt').write_bytes(b'new')
    classes=['3d_effect','colored_background','data_labels','frame','gridlines','shadow','value_axis']
    (models/'active-model.json').write_text(json.dumps(dict(weights='roboflow-v4.pt',classes=classes,weak_classes=['data_labels'])))
    health=client.get('/health').json()
    assert health['model_id']=='roboflow-v4.pt'
    assert health['unsupported_classes']==[]
    assert health['weak_classes']==['data_labels']
    (models/'active-model.json').unlink()
    assert client.get('/health').json()['model_id']=='rule-a-quick.pt'
