from pathlib import Path
from PIL import Image
from ultralytics import YOLO
import torch,json,time,sys
torch.set_num_threads(4)
REPO=Path(__file__).resolve().parents[1]
root=REPO/'.training/rule-a-quick'
classes=['colored_background','gridlines','frame']
images=sorted((root/'test/images').glob('*.png'))
def iou(a,b):
 x1,y1,x2,y2=a;u1,v1,u2,v2=b
 inter=max(0,min(x2,u2)-max(x1,u1))*max(0,min(y2,v2)-max(y1,v1))
 return inter/max(1,(x2-x1)*(y2-y1)+(u2-u1)*(v2-v1)-inter)
reports=[]
for name,path,size in [('previous_deployed',str(REPO/'models/detector.pt'),384),('previous_at_512',str(REPO/'models/detector.pt'),512),('candidate',str(root/'runs/pilot/weights/best.pt'),512)]:
 model=YOLO(path);counts={c:{'tp':0,'fp':0,'fn':0} for c in classes};clean_images=0;clean_with_detections=0
 start=time.time()
 for image in images:
  im=Image.open(image).convert('RGB');w,h=im.size
  truth=[]
  for line in (root/'test/labels'/image.with_suffix('.txt').name).read_text().splitlines():
   cls,x,y,bw,bh=map(float,line.split());truth.append((classes[int(cls)],[(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h]))
  r=model.predict(im,imgsz=size,conf=.3,device='cpu',verbose=False)[0]
  predictions=[(r.names[int(b.cls[0])],b.xyxy[0].tolist(),float(b.conf[0])) for b in r.boxes if r.names[int(b.cls[0])] in classes]
  if not truth:
   clean_images+=1;clean_with_detections+=bool(predictions)
  used=set()
  for cls,box,score in sorted(predictions,key=lambda p:-p[2]):
   matches=[(iou(box,tbox),j) for j,(tc,tbox) in enumerate(truth) if tc==cls and j not in used]
   best=max(matches,default=(0,-1))
   if best[0]>=.5:counts[cls]['tp']+=1;used.add(best[1])
   else:counts[cls]['fp']+=1
  for j,(cls,box) in enumerate(truth):
   if j not in used:counts[cls]['fn']+=1
 for stats in counts.values():
  stats['precision']=round(stats['tp']/max(1,stats['tp']+stats['fp']),3)
  stats['recall']=round(stats['tp']/max(1,stats['tp']+stats['fn']),3)
 tp=sum(v['tp'] for v in counts.values());fp=sum(v['fp'] for v in counts.values());fn=sum(v['fn'] for v in counts.values())
 r={'model':name,'size':size,'images':len(images),'confidence':.3,'matching_iou':.5,'per_class':counts,'precision':round(tp/max(1,tp+fp),3),'recall':round(tp/max(1,tp+fn),3),'clean_images':clean_images,'clean_images_with_detections':clean_with_detections,'seconds':round(time.time()-start,1)}
 reports.append(r);print(json.dumps(r),flush=True)
 if name=='candidate':
  r=model.predict(str(REPO/'docs/images/public-chart-test-page.png'),imgsz=512,conf=.3,device='cpu',verbose=False)[0]
  web=[{'class':r.names[int(b.cls[0])],'confidence':round(float(b.conf[0]),3),'box':b.xyxy[0].tolist()} for b in r.boxes]
  print('PUBLIC_WEBPAGE',json.dumps(web),flush=True)
report={'test_design':'64 existing generated images: 16 compliant, 48 non-compliant. Train/validation/test grouped by pair_id to avoid paired-chart leakage in this run. Not real-world accuracy. All models tested at confidence 0.30, boxes matched at IoU >= 0.50. No test images used for this fine-tuning run or epoch selection. Overlap with ancestor Roboflow training images was not audited.','results':reports,'public_webpage_predictions':web}
(REPO/'quick-model-evaluation.json').write_text(json.dumps(report,indent=2))
