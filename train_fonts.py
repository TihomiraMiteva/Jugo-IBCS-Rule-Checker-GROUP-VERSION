"""Synthetic font appearance baseline; semantic exceptions require human review."""
import json, random
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
ROOT=Path(__file__).resolve().parent

def features(image):
    import cv2
    gray=np.asarray(image.convert('L'))
    bg=float(np.median(np.concatenate([gray[0],gray[-1],gray[:,0],gray[:,-1]])))
    ink=np.abs(gray.astype(float)-bg)
    ink=(ink/max(20,float(ink.max()))*255).clip(0,255).astype('uint8')
    ys,xs=np.where(ink>55)
    if len(xs):ink=ink[ys.min():ys.max()+1,xs.min():xs.max()+1]
    target=Image.new('L',(192,48));resized=ImageOps.contain(Image.fromarray(ink),(184,40));target.paste(resized,((192-resized.width)//2,(48-resized.height)//2))
    return cv2.HOGDescriptor((192,48),(16,16),(8,8),(8,8),9).compute(np.asarray(target)).ravel()

def main():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report
    import joblib
    fonts=Path('C:/Windows/Fonts')
    groups={'neutral':['arial.ttf','calibri.ttf','segoeui.ttf','tahoma.ttf','verdana.ttf','corbel.ttf','consola.ttf'],
            'decorative':['times.ttf','georgia.ttf','comic.ttf','impact.ttf','cour.ttf','cambria.ttc']}
    samples=['Quarterly revenue','Sales by region','Operating margin','Business performance','Actual versus plan','Profit 2026','North East South West','Annual forecast','Revenue EUR million','Q1 Q2 Q3 Q4','Net growth','Customer retention']
    rng=random.Random(42);X=[];y=[];test_x=[];test_y=[]
    for label,names in groups.items():
        for fi,name in enumerate(names):
            path=fonts/name
            if not path.exists():continue
            for _ in range(90):
                text=rng.choice(samples);font=ImageFont.truetype(str(path),rng.choice([18,22,28,34,42]));box=font.getbbox(text)
                image=Image.new('RGB',(box[2]-box[0]+12,box[3]-box[1]+12),'white')
                ImageDraw.Draw(image).text((6-box[0],6-box[1]),text,font=font,fill=rng.choice(['black','#12344d','#555555']))
                vector=features(image)
                if fi==len(names)-1:test_x.append(vector);test_y.append(label)
                else:X.append(vector);y.append(label)
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.03,max_iter=400,random_state=42));model.fit(X,y)
    report=classification_report(test_y,model.predict(test_x),output_dict=True,zero_division=0)
    (ROOT/'models').mkdir(exist_ok=True);joblib.dump(model,ROOT/'models'/'fonts.joblib')
    metadata={'source':'Synthetic text crops from installed Windows fonts','train_samples':len(X),'test_samples':len(test_x),'held_out_fonts':['consola.ttf','cambria.ttc'],'report':report,'limitations':'Appearance-only. Not evaluated on real chart crops. Serif and semantic exceptions require review.'}
    (ROOT/'models'/'fonts-report.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(json.dumps({'train_samples':len(X),'held_out_samples':len(test_x),'synthetic_accuracy':report['accuracy']}))
if __name__=='__main__':main()
