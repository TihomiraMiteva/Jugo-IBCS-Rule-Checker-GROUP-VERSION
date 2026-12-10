from pathlib import Path
import csv,random,shutil,json,time,hashlib,argparse
import torch,yaml
from ultralytics import YOLO

torch.set_num_threads(4)
REPO=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--source',type=Path,required=True,help='Existing dataset_rule_a folder containing manifest.csv, images and YOLO labels')
args=parser.parse_args()
source=args.source.resolve()
dest=REPO/'.training/rule-a-quick'
if dest.exists():raise SystemExit('Use a fresh .training/rule-a-quick folder to prevent mixing splits.')
rng=random.Random(1726)
rows=list(csv.DictReader((source/'manifest.csv').open()))
chosen={}
def group_split(row):
 bucket=int(hashlib.sha256(row['pair_id'].encode()).hexdigest()[:8],16)%10
 return 'val' if bucket==8 else 'test' if bucket==9 else 'train'
for split,counts in [('train',(48,144)),('val',(16,48)),('test',(16,48))]:
 selected=[]
 for compliance,count in zip(['compliant','non_compliant'],counts):
  candidates=[r for r in rows if group_split(r)==split and r['compliance']==compliance]
  rng.shuffle(candidates)
  selected.extend(candidates[:count])
 chosen[split]=selected
 for kind in ['images','labels']:(dest/split/kind).mkdir(parents=True,exist_ok=True)
 for r in selected:
  image=source/r['file']; label=source/str(Path(r['file'])).replace('images','labels').replace('.png','.txt')
  shutil.copy2(image,dest/split/'images'/image.name)
  shutil.copy2(label,dest/split/'labels'/label.name)
pair_sets={s:{r['pair_id'] for r in rs} for s,rs in chosen.items()}
assert not (pair_sets['train']&pair_sets['val'] or pair_sets['train']&pair_sets['test'] or pair_sets['val']&pair_sets['test']), 'Pair leakage across source splits'
config={'path':str(dest),'train':'train/images','val':'val/images','test':'test/images','names':['colored_background','gridlines','frame']}
(dest/'data.yaml').write_text(yaml.safe_dump(config))
(dest/'selection.json').write_text(json.dumps(chosen,indent=2))
start=time.time()
model=YOLO(str(REPO/'models/detector.pt'))
model.train(data=str(dest/'data.yaml'),epochs=10,imgsz=512,batch=8,nbs=8,optimizer='AdamW',lr0=.001,device='cpu',workers=0,patience=5,project=str(dest/'runs'),name='pilot',exist_ok=True,plots=False,amp=False,
 hsv_h=0,hsv_s=.1,hsv_v=.1,degrees=0,translate=.08,scale=.2,shear=0,perspective=0,flipud=0,fliplr=0,mosaic=0,mixup=0,auto_augment=None,erasing=0,seed=1726)
print(json.dumps({'elapsed_seconds':round(time.time()-start),'best':str(dest/'runs/pilot/weights/best.pt')}),flush=True)
