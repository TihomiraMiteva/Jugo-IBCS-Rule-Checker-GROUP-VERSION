import sys
from pathlib import Path
from PIL import Image,ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from chart_regions import chart_regions,has_chart_context,has_frame_edges,merge_detections
from pipeline import Pipeline

def test_panel_is_located_inside_a_page():
    image=Image.new('RGB',(1000,700),'#e5e8ef')
    ImageDraw.Draw(image).rectangle((350,180,800,500),fill='white')
    regions=chart_regions(image)
    assert any(r['box'][0]<350 and r['box'][1]<180 and r['box'][0]+r['box'][2]>800 and r['box'][1]+r['box'][3]>500 for r in regions)

def test_menu_numbers_are_not_chart_context():
    region={'box':[0,0,300,300]}
    assert not has_chart_context(region,[{'text':str(n),'box':[20,n*50+10,20,15]} for n in range(4)])
    assert has_chart_context(region,[{'text':str(n),'box':[40+n*70,40+n*50,20,15]} for n in range(3)])

def test_dashed_canvas_guide_does_not_split_chart_at_device_scale():
    image=Image.new('RGB',(1000,700),'#e5e8ef');draw=ImageDraw.Draw(image)
    draw.rectangle((350,180,800,500),fill='white')
    for y in range(180,500,12):draw.line((650,y,650,y+7),fill='#d9dce4',width=1)
    for scale in (1,1.25):
        scaled=image.resize((round(image.width*scale),round(image.height*scale)))
        regions=chart_regions(scaled)
        assert any(r['box'][0]<350*scale and r['box'][0]+r['box'][2]>800*scale and r['box'][1]<180*scale and r['box'][1]+r['box'][3]>500*scale for r in regions)

def test_crop_predictions_are_mapped_back_and_merged(monkeypatch):
    import pipeline
    image=Image.new('RGB',(900,700),'white')
    regions=[{'box':[300,200,400,300],'source':'panel'},{'box':[310,210,400,300],'source':'grid'}]
    monkeypatch.setattr(pipeline,'chart_regions',lambda im:regions)
    monkeypatch.setattr(pipeline,'has_chart_context',lambda r,t:True)
    p=Pipeline()
    calls=[]
    def detect(crop,confidence):
        calls.append(crop.size)
        return [{'class':'colored_background','confidence':.8,'box':[20,30,300,200]}]
    monkeypatch.setattr(p,'detect',detect)
    detections,actual=p.detect_chart_regions(image,[],.3)
    assert calls==[(400,300),(400,300)]
    assert len(detections)==1
    assert detections[0]['box']==[320,230,300,200]
    assert actual==regions

def test_fallback_retains_full_image(monkeypatch):
    import pipeline
    monkeypatch.setattr(pipeline,'chart_regions',lambda im:[])
    p=Pipeline();seen=[]
    monkeypatch.setattr(p,'detect',lambda image,confidence:seen.append(image.size) or [])
    assert p.detect_chart_regions(Image.new('RGB',(600,400)),[],.3)==([],[])
    assert seen==[(600,400)]

def test_crop_edges_and_axes_do_not_count_as_frames():
    image=Image.new('RGB',(500,350),'white');draw=ImageDraw.Draw(image)
    draw.line((10,10,10,340),fill='black',width=2)
    draw.line((10,340,490,340),fill='black',width=2)
    assert not has_frame_edges(image,[0,0,500,350])
    draw.rectangle((10,10,490,340),outline='#7f7f7f',width=2)
    assert has_frame_edges(image,[0,0,500,350])
