from pathlib import Path
from PIL import Image
from ultralytics import YOLO
import json,time
root=Path(__file__).resolve().parents[1]
model=YOLO(str(root/'models/detector.pt'))
im=Image.open(root/'docs/images/public-chart-test-page.png').convert('RGB')
report=[]
for name,region in [('full',(0,0,im.width,im.height)),('right',(int(im.width*.25),0,im.width,im.height)),('bottom_right',(int(im.width*.25),int(im.height*.25),im.width,im.height))]:
 for size in [384,640,960,1280]:
  start=time.perf_counter()
  r=model.predict(im.crop(region),imgsz=size,conf=.05,device='cpu',verbose=False)[0]
  entry={'region':name,'size':size,'seconds':round(time.perf_counter()-start,2),'detections':[{'class':r.names[int(b.cls[0])],'confidence':round(float(b.conf[0]),3),'box':b.xyxy[0].tolist()} for b in r.boxes]}
  report.append(entry)
  print(json.dumps(entry),flush=True)
(root/'inference-resolution-check.json').write_text(json.dumps(report,indent=2))
