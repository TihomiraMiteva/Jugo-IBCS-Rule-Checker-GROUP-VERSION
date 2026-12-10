import os
import io
import re
import json
import threading
from pathlib import Path
import numpy as np
from PIL import Image
from rules import evaluate
from chart_regions import chart_regions, has_chart_context, has_frame_edges, merge_detections

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.runtime'))

class Pipeline:
    def __init__(self):
        self.model = None
        self.ocr = None
        self.font = None
        self.lock = threading.Lock()
        self.load_error = None
        self.ocr_error = None
        self.hosted = bool(os.getenv('ROBOFLOW_API_KEY'))
        self.model_id = os.getenv('ROBOFLOW_MODEL_ID', 'ibcs-rule-checker-1-yolo26n-t1')
        pilot = ROOT/'models'/'rule-a-quick.pt'
        default_weights = pilot if pilot.exists() else ROOT/'models'/'detector.pt'
        self.model_metadata = {}
        try:
            metadata = json.loads((ROOT/'models'/'active-model.json').read_text(encoding='utf-8'))
            filename = metadata.get('weights', '')
            candidate = ROOT/'models'/filename
            if filename and Path(filename).name == filename and candidate.is_file():
                default_weights = candidate
                self.model_metadata = metadata
        except (OSError, ValueError, TypeError):
            pass
        self.weights = Path(os.getenv('IBCS_MODEL_PATH', str(default_weights)))
        if self.weights.resolve() != default_weights.resolve():
            self.model_metadata = {}
        self.ocr_attempted = False
        self.font_enabled = os.getenv('IBCS_FONT_CHECKS', '0') == '1'

    def health(self):
        unsupported = ['3d_effect','shadow','value_axis','data_labels'] if self.weights.name=='rule-a-quick.pt' and not self.hosted else ['shadow']
        note = 'Focused Rule A pilot: backgrounds, gridlines and frames.' if self.weights.name=='rule-a-quick.pt' and not self.hosted else 'Student baseline. Findings need review.'
        if self.model_metadata and not self.hosted:
            all_classes = ['3d_effect','colored_background','data_labels','frame','gridlines','shadow','value_axis']
            unsupported = [name for name in all_classes if name not in self.model_metadata.get('classes', [])]
            note = self.model_metadata.get('note', note)
        return {'detector_configured':self.hosted or self.weights.exists(),
                'mode':'roboflow-hosted' if self.hosted else 'local',
                'model_id':self.model_id if self.hosted else self.weights.name,
                'ocr':'ready' if self.ocr is not None else ('unavailable' if self.ocr_attempted else 'loads on first analysis'),
                'font_classifier':self.font_enabled and (ROOT/'models'/'fonts.joblib').exists(),
                'chart_localization':'automatic visual panels with OCR context; full-image fallback',
                'unsupported_classes':unsupported,
                'trained_classes':self.model_metadata.get('classes', []) if not self.hosted else [],
                'weak_classes':self.model_metadata.get('weak_classes', []) if not self.hosted else [],
                'note':note}

    def detect(self, image, confidence):
        if self.hosted:
            import httpx
            buf=io.BytesIO(); image.save(buf, format='JPEG', quality=92)
            import base64
            # API key is never included in logs, UI or error messages.
            resp=httpx.post('https://detect.roboflow.com/'+self.model_id,
                            params={'api_key':os.environ['ROBOFLOW_API_KEY'],'confidence':round(confidence*100)},
                            content=base64.b64encode(buf.getvalue()),
                            headers={'Content-Type':'application/x-www-form-urlencoded'},timeout=90)
            if resp.status_code != 200:
                raise RuntimeError(f'Roboflow inference returned HTTP {resp.status_code}. Check backend model configuration.')
            return [{'class':p['class'],'confidence':p['confidence'],
                     'box':[p['x']-p['width']/2,p['y']-p['height']/2,p['width'],p['height']]} for p in resp.json().get('predictions',[])]
        if not self.weights.exists():
            raise RuntimeError('No detector weights are installed. Put trained weights in models/detector.pt, or configure hosted inference in the backend.')
        if self.model is None:
            from ultralytics import YOLO
            self.model=YOLO(str(self.weights))
        size=int(self.model.overrides.get('imgsz',640))
        result=self.model.predict(image,conf=confidence,imgsz=size,verbose=False,device='cpu')[0]
        out=[]
        for box in result.boxes:
            x1,y1,x2,y2=box.xyxy[0].cpu().tolist()
            out.append({'class':result.names[int(box.cls[0])],'confidence':float(box.conf[0]),'box':[x1,y1,x2-x1,y2-y1]})
        return out

    def read_text(self, image):
        if not self.ocr_attempted:
            self.ocr_attempted=True
            try:
                from rapidocr_onnxruntime import RapidOCR
                self.ocr=RapidOCR()
            except Exception as exc:
                self.ocr_error=type(exc).__name__
        if self.ocr is None:
            return []
        try:
            result,_=self.ocr(np.asarray(image))
            texts=[]
            for quad,text,score in result or []:
                xy=np.asarray(quad); lo=xy.min(axis=0); hi=xy.max(axis=0)
                if float(score) >= .5:
                    texts.append({'text':text,'confidence':float(score),'box':[float(lo[0]),float(lo[1]),float(hi[0]-lo[0]),float(hi[1]-lo[1])]})
            return texts
        except Exception:
            self.ocr_error='OCR inference failed'
            return []

    def check_fonts(self, image, texts):
        path=ROOT/'models'/'fonts.joblib'
        if not self.font_enabled or not path.exists():
            return []
        if self.font is None:
            import joblib
            self.font=joblib.load(path)
        from train_fonts import features
        hints=[]
        for t in texts:
            if len(t['text']) < 3 or not re.search('[A-Za-z]', t['text']):
                continue
            x,y,w,h=t['box']
            crop=image.crop((max(0,x-2),max(0,y-2),min(image.width,x+w+2),min(image.height,y+h+2)))
            scores=self.font.predict_proba([features(crop)])[0]
            index=list(self.font.classes_).index('decorative')
            if scores[index] >= .9:
                hints.append({'class':'decorative_font','confidence':float(scores[index]),'box':t['box']})
        return hints[:12]

    def detect_chart_regions(self, image, texts, confidence):
        regions=[r for r in chart_regions(image) if has_chart_context(r,texts)]
        detections=[]
        # Standalone charts and layouts without a supported panel retain the
        # original full-image path. Confirmed panels prevent UI-wide detections.
        if not regions:
            return self.detect(image,confidence),[]
        for region in regions:
            x,y,w,h=region['box']
            crop=image.crop((x,y,x+w,y+h))
            for detected in self.detect(crop,confidence):
                dx,dy,dw,dh=detected['box']
                mapped={**detected,'box':[dx+x,dy+y,dw,dh],
                        'source':'chart_crop','chart_region':region['box']}
                if mapped['class']=='frame' and not has_frame_edges(image,mapped['box']):continue
                detections.append(mapped)
        return merge_detections(detections),regions

    def run(self, image, confidence=.3, complex_chart=False):
        with self.lock:
            texts=self.read_text(image)
            detections,regions=self.detect_chart_regions(image,texts,confidence)
            hints=self.check_fonts(image,texts)
        findings=evaluate(detections,texts,hints,confidence,complex_chart)
        warnings=['Review every suggestion. This small baseline does not certify IBCS compliance.']
        if 'shadow' in self.health()['unsupported_classes']:
            warnings.append('Shadow detection is unsupported by this model.')
        if self.model_metadata and not self.hosted:
            warnings.append(self.model_metadata.get('limitations', 'Fine-tuned on annotated charts; accuracy on unseen real websites is not established.'))
        warnings.append('Chart crops are located using visual panels and numeric-text context; charts without clear boundaries or readable numbers may be missed. Crop locations are not violation evidence.')
        if not self.hosted and self.weights.name=='rule-a-quick.pt':
            warnings.insert(0,'Focused three-class detector trained on a subset of your generated dataset: colored backgrounds, gridlines and frames. Real-website accuracy is not established. Data-label context uses OCR; 3D and value-axis detection are not included in this pilot.')
        if not self.hosted and self.weights.name=='detector.pt' and (ROOT/'models'/'demo-adaptation.json').exists():
            warnings.insert(0,'Demo-adapted detector: fine-tuned on synthetic charts. Real-dashboard performance is not established.')
        if self.ocr is None or self.ocr_error:
            warnings.append('OCR is unavailable; numeric text was not verified.')
        if not self.font_enabled or not (ROOT/'models'/'fonts.joblib').exists():
            warnings.append('Font classification is disabled; SI 2.3 was not checked. The synthetic-font baseline needs more validation.')
        else:
            warnings.append('Font suggestions come from a small synthetic-font model and need manual review.')
        return {'width':image.width,'height':image.height,'findings':findings,
                'detections':detections,'text_regions':len(texts),'chart_regions':regions,
                'analysis_scope':'chart_crops' if regions else 'full_image_fallback','mode':self.health()['mode'],
                'model_id':self.health()['model_id'],'warnings':warnings,
                'summary':(f'{len(findings)} potential issue'+('s' if len(findings)!=1 else '')+' to review') if findings else ('No chart features detected. Unable to assess compliance from this scan.' if not detections else 'No potential violations detected. This does not prove compliance.')}
