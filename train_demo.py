"""Optional synthetic-chart adaptation of the real Roboflow baseline.

Does not replace or alter any Roboflow workspace data. Synthetic validation scores
are not evidence of performance on real dashboards.
"""
import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import yaml

ROOT=Path(__file__).resolve().parent
CLASSES=['3d_effect','colored_background','data_labels','frame','gridlines','value_axis']

def generate(path,count=80):
    rng=random.Random(603)
    font_path='C:/Windows/Fonts/arial.ttf'
    for i in range(count):
        split='train' if i<64 else 'val'
        for kind in ('images','labels'):(path/split/kind).mkdir(parents=True,exist_ok=True)
        width=rng.choice([800,900,1000]);height=rng.choice([440,480,560])
        image=Image.new('RGB',(width,height),'white');draw=ImageDraw.Draw(image)
        x0=rng.randint(55,85);y0=rng.randint(65,90);x1=width-rng.randint(35,70);y1=height-rng.randint(50,75)
        font=ImageFont.truetype(font_path,rng.choice([16,18,20]));title=ImageFont.truetype(font_path,26)
        draw.text((x0,18),rng.choice(['Quarterly revenue','Sales by region','Operating profit','Business performance']),font=title,fill='#12344d')
        labels=[]
        def box(cls,coords):
            a,b,c,d=coords
            labels.append(f'{CLASSES.index(cls)} {(a+c)/2/width:.6f} {(b+d)/2/height:.6f} {(c-a)/width:.6f} {(d-b)/height:.6f}')
        filled=rng.random()<.65;grid=rng.random()<.6;frame=rng.random()<.55;values=rng.random()<.8
        if filled:
            draw.rectangle((x0,y0,x1,y1),fill=rng.choice(['#b4d4ec','#d6e9f6','#fae0c6','#e1ebde','#e7d8e7']))
            box('colored_background',(x0,y0,x1,y1))
        if grid:
            for tick in range(0,21,4):
                y=y1-tick/20*(y1-y0);draw.line((x0,y,x1,y),fill='#8396a8',width=1)
            box('gridlines',(x0,y0,x1,y1))
        for tick in range(0,21,4):
            y=y1-tick/20*(y1-y0);draw.text((x0-30,y-8),str(tick),font=font,fill='#12344d')
        box('value_axis',(x0-35,y0-10,x0-3,y1+10))
        n=rng.choice([4,5,6]);gap=(x1-x0)/n
        for j in range(n):
            v=rng.randint(5,19);bx=x0+(j+.25)*gap;bw=gap*.5;by=y1-v/20*(y1-y0)
            draw.rectangle((bx,by,bx+bw,y1),fill=rng.choice(['#12344d','#34424d','#555555']))
            draw.text((bx+bw*.25,y1+13),'Q'+str(j+1),font=font,fill='#12344d')
            if values:
                text=str(v);bounds=draw.textbbox((bx+bw*.25,by-25),text,font=font)
                draw.text((bx+bw*.25,by-25),text,font=font,fill='#12344d');box('data_labels',bounds)
        if frame:
            draw.rectangle((x0,y0,x1,y1),outline='#12344d',width=rng.choice([2,3,4]));box('frame',(x0,y0,x1,y1))
        image.save(path/split/'images'/f'chart_{i:03}.png')
        (path/split/'labels'/f'chart_{i:03}.txt').write_text('\n'.join(labels))
    config={'path':str(path.resolve()),'train':'train/images','val':'val/images','names':CLASSES}
    (path/'data.yaml').write_text(yaml.safe_dump(config),encoding='utf-8')

if __name__=='__main__':
    import argparse,os
    parser=argparse.ArgumentParser();parser.add_argument('--data',default=str(ROOT/'.synthetic'));parser.add_argument('--epochs',type=int,default=30);parser.add_argument('--output',default=str(ROOT/'synthetic-runs'));parser.add_argument('--source',default=str(ROOT/'models'/'roboflow-baseline.pt'));args=parser.parse_args()
    path=Path(args.data);generate(path)
    os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'.runtime'))
    import torch; torch.set_num_threads(4)
    from ultralytics import YOLO
    model=YOLO(args.source)
    model.train(data=str(path/'data.yaml'),epochs=args.epochs,imgsz=384,batch=8,nbs=8,optimizer='AdamW',lr0=.001,device='cpu',workers=0,patience=12,project=args.output,name='adapted',exist_ok=True,plots=False,amp=False,
                hsv_h=0,hsv_s=0,hsv_v=0,degrees=0,translate=0,scale=0,shear=0,perspective=0,flipud=0,fliplr=0,mosaic=0,mixup=0,auto_augment=None,erasing=0,seed=603)

