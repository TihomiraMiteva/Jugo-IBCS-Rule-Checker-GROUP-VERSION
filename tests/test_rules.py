import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rules import evaluate
def det(cls,box=(100,100,300,200),confidence=.8):
    return {'class':cls,'box':list(box),'confidence':confidence}
def test_background_maps_to_rule():
    r=evaluate([det('colored_background')]); assert r[0]['rule']=='SI 1.2'; assert r[0]['review_required']; assert r[0]['rule_url'].startswith('https://www.ibcs.com/')
def test_axis_and_labels_are_context():
    assert evaluate([det('value_axis')])==[]; assert evaluate([det('data_labels')])==[]; assert evaluate([det('gridlines')])==[]
def test_nearby_labels_allow_grid_suggestion():
    r=evaluate([det('gridlines'),det('data_labels',(130,120,40,20))]); assert r[0]['rule']=='SI 3.1'; assert 'many series' in r[0]['message']
def test_other_chart_labels_do_not_trigger():
    assert evaluate([det('gridlines'),det('data_labels',(1200,200,40,20))])==[]
def test_complex_chart_exception():
    r=evaluate([det('gridlines'),det('data_labels',(130,120,40,20))],complex_chart=True); assert 'reference lines may be useful' in r[0]['message']
def test_low_confidence_and_invalid_boxes():
    assert evaluate([det('frame',confidence=.1),det('frame',(0,0,-1,2)),det('frame',confidence=float('nan'))])==[]
def test_duplicate_suppression():
    assert len(evaluate([det('frame'),det('frame')]))==1
def test_font_explicitly_experimental():
    r=evaluate([],font_hints=[det('decorative_font')]); assert r[0]['rule']=='SI 2.3'; assert 'experimental' in r[0]['message']
def test_3d_maps_to_style_rule():
    assert evaluate([det('3d_effect')])[0]['rule']=='SI 2.1'
def test_interior_ocr_numeric_context():
    texts=[{'text':'12','box':[160,180,20,15]},{'text':'15','box':[240,140,20,15]},{'text':'18','box':[320,130,20,15]}]
    assert evaluate([det('gridlines')],texts)[0]['rule']=='SI 3.1'
def test_axis_ticks_alone_are_not_data_label_context():
    texts=[{'text':str(n),'box':[85,120+n*5,10,15]} for n in range(4)]
    assert evaluate([det('gridlines')],texts)==[]
