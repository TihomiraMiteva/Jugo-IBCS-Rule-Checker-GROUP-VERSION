"""Bounded visual proposals for chart panels; proposals are NOT compliance detections."""
import cv2
import numpy as np
import re


def intersection_over_union(a, b):
    x,y,w,h=a;u,v,s,t=b
    area=max(0,min(x+w,u+s)-max(x,u))*max(0,min(y+h,v+t)-max(y,v))
    return area/max(1,w*h+s*t-area)


def chart_regions(image, limit=8):
    """Find flat panel backgrounds and repeated horizontal plot lines.

    All coordinates refer to the input image. No site names, labels or known
    screenshot coordinates are used. Full-image inference remains a fallback.
    """
    factor=min(1,1400/max(image.size))
    size=(max(1,round(image.width*factor)),max(1,round(image.height*factor)))
    rgb=np.asarray(image.convert('RGB').resize(size))
    h,w=rgb.shape[:2]
    if min(w,h)<100:return []
    candidates=[]
    def add(x,y,bw,bh,kind):
        if bw<140 or bh<95 or not .5<bw/bh<5 or bw*bh>w*h*.85:return
        pad=max(4,round(min(bw,bh)*.025))
        x1=max(0,x-pad);y1=max(0,y-pad);x2=min(w,x+bw+pad);y2=min(h,y+bh+pad)
        candidates.append({'box':[x1,y1,x2-x1,y2-y1],'source':kind})

    # Connected flat backgrounds preserve a chart's title, ticks and margins.
    quant=(rgb//8).astype(np.uint16)
    codes=(quant[:,:,0]*1024+quant[:,:,1]*32+quant[:,:,2])
    colors,counts=np.unique(codes[::3,::3],return_counts=True)
    for code in colors[np.argsort(counts)[-8:]]:
        color=np.array([int(code)//1024,(int(code)//32)%32,int(code)%32])*8+3
        mask=(np.abs(rgb.astype(np.int16)-color).max(axis=2)<=4).astype(np.uint8)*255
        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x,y,bw,bh=cv2.boundingRect(contour)
            if cv2.contourArea(contour)<bw*bh*.65:continue
            add(x,y,bw,bh,'panel')

    # Repeated, similarly aligned lines propose plot regions on seamless pages.
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    edges=cv2.Canny(gray,12,35)
    lines=cv2.HoughLinesP(edges,1,np.pi/180,threshold=40,minLineLength=max(100,w//10),maxLineGap=8)
    horizontal=[]
    for x1,y1,x2,y2 in ([] if lines is None else lines[:,0]):
        if abs(int(y1)-int(y2))<=2:
            horizontal.append((min(int(x1),int(x2)),max(int(x1),int(x2)),(int(y1)+int(y2))//2))
    for left,right,row in horizontal:
        aligned=[(l,r,y) for l,r,y in horizontal if abs(l-left)<15 and abs(r-right)<15]
        rows=[]
        for y in sorted(y for _,_,y in aligned):
            if not rows or y-rows[-1]>4:rows.append(y)
        if len(rows)<3:continue
        # A regular run avoids treating three unrelated page separators as a plot.
        for start in range(len(rows)-2):
            a,b,c=rows[start:start+3];gap1=b-a;gap2=c-b
            if min(gap1,gap2)<8 or max(gap1,gap2)>min(gap1,gap2)*1.5:continue
            top=a;bottom=c
            for y in rows[start+3:]:
                if .65*gap2<=y-bottom<=1.5*gap2:bottom=y
                else:break
            bw=right-left;bh=bottom-top
            # Include the title and axis-label context around the plot.
            add(max(0,left-int(bw*.15)),max(0,top-int(bh*.25)),min(w-left+int(bw*.15),int(bw*1.25)),min(h-top+int(bh*.25),int(bh*1.5)),'grid')
    selected=[]
    for item in sorted(candidates,key=lambda c:c['box'][2]*c['box'][3],reverse=True):
        if any(intersection_over_union(item['box'],s['box'])>.75 for s in selected):continue
        x,y,bw,bh=item['box']
        selected.append({'box':[round(x/factor),round(y/factor),round(bw/factor),round(bh/factor)],'source':item['source']})
        if len(selected)>=limit:break
    return selected


def merge_detections(detections, iou_threshold=.5):
    """Suppress duplicate model boxes from overlapping crops, class by class."""
    out=[]
    for item in sorted(detections,key=lambda d:d['confidence'],reverse=True):
        if any(d['class']==item['class'] and intersection_over_union(d['box'],item['box'])>iou_threshold for d in out):continue
        out.append(item)
    return out


def has_chart_context(region, texts):
    """Require numeric text spread across a panel, rather than a menu or toolbar."""
    x,y,w,h=region['box'];points=[]
    for item in texts:
        if not re.fullmatch(r'[+−\-$€£]?\s*\d[\d\s.,%kKmMbB]*',item.get('text','').strip()):continue
        tx,ty,tw,th=item['box'];cx=tx+tw/2;cy=ty+th/2
        if x<cx<x+w and y<cy<y+h:points.append((cx,cy))
    return len(points)>=3 and np.ptp([p[0] for p in points])>w*.2 and np.ptp([p[1] for p in points])>h*.12


def has_frame_edges(image, box):
    """A crop edge or flat background alone is not evidence of a drawn frame."""
    x,y,w,h=box
    x1=max(0,int(x));y1=max(0,int(y));x2=min(image.width,int(x+w));y2=min(image.height,int(y+h))
    if x2-x1<20 or y2-y1<20:return False
    gray=cv2.cvtColor(np.asarray(image.crop((x1,y1,x2,y2)).convert('RGB')),cv2.COLOR_RGB2GRAY)
    edge=cv2.Canny(gray,30,90)>0
    h,w=edge.shape;px=max(3,round(w*.07));py=max(3,round(h*.07))
    # Four long sides distinguish an enclosing border from two axes or text.
    return bool(min(edge[:py].mean(axis=1).max(),edge[-py:].mean(axis=1).max(),edge[:,:px].mean(axis=0).max(),edge[:,-px:].mean(axis=0).max())>.55)
