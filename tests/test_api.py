import sys,base64,io
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from PIL import Image
import api

def client():return TestClient(api.app,base_url='http://127.0.0.1:8765')
def test_health():
    response=client().get('/health');assert response.status_code==200;assert response.json()['api']=='FastAPI'
def test_web_origin_rejected():
    assert client().get('/health',headers={'Origin':'https://example.com'}).status_code==403
def test_extension_origin_allowed():
    origin='chrome-extension://'+'a'*32
    response=client().get('/health',headers={'Origin':origin});assert response.status_code==200;assert response.headers['access-control-allow-origin']==origin
def test_dns_rebinding_host_rejected():
    assert client().get('/health',headers={'Host':'attacker.example'}).status_code==403
def test_invalid_image_rejected():
    assert client().post('/analyse',json={'image':'data:image/png;base64,not-base64'}).status_code==400
def test_model_weights_not_served():
    assert client().get('/models/detector.pt').status_code==404
def test_no_checker_frontend_at_root():
    response=client().get('/');assert response.headers['content-type'].startswith('application/json')
def test_request_image_reaches_pipeline(monkeypatch):
    buffer=io.BytesIO();Image.new('RGB',(80,60),'white').save(buffer,format='PNG')
    def run(image,confidence,complex_chart):
        assert image.size==(80,60);assert confidence==.3;assert complex_chart is False
        return {'findings':[{'rule':'SI 1.2'}],'width':80,'height':60}
    monkeypatch.setattr(api.pipeline,'run',run)
    response=client().post('/analyse',json={'image':'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode()})
    assert response.status_code==200;assert response.json()['findings'][0]['rule']=='SI 1.2'
def test_preflight():
    assert client().options('/analyse',headers={'Origin':'chrome-extension://'+'a'*32}).status_code==204
