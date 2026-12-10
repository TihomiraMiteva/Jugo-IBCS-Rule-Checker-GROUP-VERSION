"""FastAPI endpoint for the toolbar extension; image data stays in memory."""
import base64, binascii, io, json, threading
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, FileResponse, Response
from pydantic import BaseModel, Field, StrictBool, ValidationError
from starlette.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError
from pipeline import Pipeline

ROOT=Path(__file__).resolve().parent
MAX_BODY=16*1024*1024
Image.MAX_IMAGE_PIXELS=24_000_000
pipeline=Pipeline()
_model_lock=threading.Lock()

def model_signature():
    try:
        stat=(ROOT/'models'/'active-model.json').stat()
        return (stat.st_mtime_ns,stat.st_size)
    except OSError:
        return None

_model_signature=model_signature()

def current_pipeline():
    """Use newly registered weights on the next request; in-flight scans finish normally."""
    global pipeline,_model_signature
    signature=model_signature()
    if signature!=_model_signature:
        with _model_lock:
            signature=model_signature()
            if signature!=_model_signature:
                pipeline=Pipeline()
                _model_signature=signature
    return pipeline
app=FastAPI(title='IBCS Rule Checker API',version='0.3.0',docs_url=None,redoc_url=None)

class AnalysisInput(BaseModel):
    image:str
    confidence:float=Field(default=.3,ge=.05,le=.95,allow_inf_nan=False)
    complex_chart:StrictBool=False

@app.middleware('http')
async def local_access(request:Request,call_next):
    host=request.headers.get('host','')
    origin=request.headers.get('origin','')
    permitted_origin=not origin or origin in ('http://127.0.0.1:8765','http://localhost:8765') or origin.startswith('chrome-extension://')
    if host not in ('127.0.0.1:8765','localhost:8765') or not permitted_origin:
        return JSONResponse({'error':'Origin or host not allowed'},status_code=403)
    if request.method=='OPTIONS':
        response=Response(status_code=204)
        response.headers['Access-Control-Allow-Methods']='GET, POST, OPTIONS'
        response.headers['Access-Control-Allow-Headers']='Content-Type'
    else:
        response=await call_next(request)
    if origin:
        response.headers['Access-Control-Allow-Origin']=origin
        response.headers['Vary']='Origin'
    response.headers['Cache-Control']='no-store'
    response.headers['X-Content-Type-Options']='nosniff'
    return response

@app.get('/')
def index():
    return {'service':'IBCS Rule Checker FastAPI backend','interface':'Use the Chrome extension popup.','health':'/health'}

@app.get('/health')
def health():
    return {**current_pipeline().health(),'api':'FastAPI','version':'0.3.0'}

@app.post('/analyse')
async def analyse(request:Request):
    if not request.headers.get('content-type','').startswith('application/json'):
        return JSONResponse({'error':'Expected JSON'},status_code=415)
    # Bound streamed request bodies even if Content-Length is missing or wrong.
    raw=bytearray()
    async for chunk in request.stream():
        raw.extend(chunk)
        if len(raw)>MAX_BODY:
            return JSONResponse({'error':'Image payload must be under 16 MB.'},status_code=413)
    try:
        payload=AnalysisInput.model_validate_json(bytes(raw))
        encoded=payload.image
        if not encoded.startswith(('data:image/png;base64,','data:image/jpeg;base64,','data:image/webp;base64,')):
            raise ValueError('Unsupported image type')
        image_bytes=base64.b64decode(encoded.split(',',1)[1],validate=True)
        with Image.open(io.BytesIO(image_bytes)) as source:
            if source.width*source.height>24_000_000:raise ValueError('Image too large')
            image=source.convert('RGB')
    except (ValueError,TypeError,binascii.Error,ValidationError,UnidentifiedImageError,Image.DecompressionBombError):
        return JSONResponse({'error':'Invalid image or settings. Use a PNG/JPEG/WebP under 24 megapixels.'},status_code=400)
    try:
        return await run_in_threadpool(current_pipeline().run,image,payload.confidence,payload.complex_chart)
    except Exception as exc:
        safe=str(exc) if isinstance(exc,RuntimeError) and str(exc).startswith(('No detector','Roboflow inference')) else 'Analysis failed. Check installed model and backend dependencies.'
        return JSONResponse({'error':safe},status_code=503)

# Optional developer test chart. The product interface is the extension popup.
@app.get('/demo')
def demo_chart():return FileResponse(ROOT/'web'/'demo.html')
@app.get('/style.css')
def demo_style():return FileResponse(ROOT/'web'/'style.css',media_type='text/css')
@app.get('/demo.js')
def demo_script():return FileResponse(ROOT/'web'/'demo.js',media_type='text/javascript')
