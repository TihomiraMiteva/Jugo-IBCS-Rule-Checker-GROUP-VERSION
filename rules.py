"""Contextual IBCS suggestions. Detection confidence is not compliance confidence."""
from urllib.parse import quote
import math
import re

RULE_NAMES = {
    'SI 1.2': 'Avoid colored or filled backgrounds',
    'SI 2.1': 'Avoid borders, shades, and pseudo-3D',
    'SI 2.3': 'Avoid decorative fonts',
    'SI 3.1': 'Replace grid lines and value axes with data labels',
}

def rule_url(rule):
    return 'https://www.ibcs.com/standards/page/3/#:~:text=' + quote(rule + ' ' + RULE_NAMES[rule], safe='')

def normalize_class(name):
    return name.strip().lower().replace(' ', '_').replace('-', '_')

def overlaps(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    return max(0, min(ax+aw, bx+bw)-max(ax, bx)) * max(0, min(ay+ah, by+bh)-max(ay, by))

def near(a, b):
    # Context must occupy the same chart region; other charts' labels do not qualify.
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    expanded = [ax-aw*.15, ay-ah*.15, aw*1.3, ah*1.3]
    return overlaps(expanded, b) / max(1, bw*bh) > .35

def evaluate(detections, texts=(), font_hints=(), confidence=.3, complex_chart=False):
    clean = []
    for item in detections:
        try:
            score = float(item['confidence']); box = [float(v) for v in item['box']]
            if len(box) != 4 or not all(math.isfinite(v) for v in box) or box[2] <= 0 or box[3] <= 0:
                continue
            if not math.isfinite(score) or not confidence <= score <= 1:
                continue
            clean.append({**item, 'class': normalize_class(item['class']), 'confidence': score, 'box': box})
        except (ValueError, KeyError, TypeError):
            continue
    findings = []
    def add(d, rule, title, message, evidence):
        # NMS between duplicate objects of the same class only.
        if any(f['class'] == d['class'] and overlaps(f['box'], d['box']) / max(1, min(f['box'][2]*f['box'][3], d['box'][2]*d['box'][3])) > .8 for f in findings):
            return
        findings.append({'id':len(findings)+1, 'class':d['class'], 'rule':rule,
                         'title':title, 'message':message, 'evidence':evidence,
                         'box':d['box'], 'confidence':round(d['confidence'], 3),
                         'review_required':True, 'rule_url':rule_url(rule)})
    for d in clean:
        cls = d['class']
        if cls == 'colored_background':
            add(d, 'SI 1.2', 'Colored background', 'Use a plain background behind chart content and labels. Review whether this box is within a chart rather than the surrounding website.', 'The detector located a filled or colored chart region.')
        elif cls in ('frame', '3d_effect', 'shadow'):
            title = {'frame':'Decorative frame', '3d_effect':'Pseudo-3D effect', 'shadow':'Decorative shadow'}[cls]
            add(d, 'SI 2.1', title, 'Remove this styling if it carries no information. A flat, simple chart makes values easier to compare.', 'A visual styling element was detected; its purpose needs human review.')
        elif cls in ('gridlines', 'value_axis'):
            labels = [x for x in clean if x['class'] == 'data_labels' and near(d['box'], x['box'])]
            # OCR fallback requires several numeric regions INSIDE the plot, away
            # from axis ticks, at distinct x positions. It remains a review hint.
            numeric=[]
            if cls=='gridlines':
                gx,gy,gw,gh=d['box']
                for t in texts:
                    tx,ty,tw,th=t['box'];cx=tx+tw/2;cy=ty+th/2
                    if re.fullmatch(r'[+−-]?\d[\d.,% ]*',t.get('text','').strip()) and gx+.12*gw<cx<gx+.95*gw and gy<cy<gy+.92*gh:
                        numeric.append(t)
            distinct=len({int((t['box'][0]-d['box'][0])/max(1,d['box'][2]) * 8) for t in numeric})
            ocr_labels=len(numeric)>=3 and distinct>=3
            if not labels and not ocr_labels:
                continue
            count = sum(1 for t in texts if any(near(l['box'], t['box']) for l in labels) and any(c.isdigit() for c in t.get('text','')))
            title = 'Review gridlines' if cls == 'gridlines' else 'Review the value axis'
            message = 'Direct data labels were also detected nearby. Consider removing redundant gridlines or the value axis only if the chart remains readable.'
            if complex_chart:
                message += ' You marked this as a complex chart; reference lines may be useful and should usually be retained until reviewed.'
            else:
                message += ' Keep reference lines when many series, many points, or small multiples need them.'
            evidence=f'Nearby data-label region detected. OCR found {count} numeric text regions within that context.' if labels else f'OCR found {len(numeric)} numeric regions across the plot interior, suggesting direct labels. This context is inferred and needs review.'
            add(d, 'SI 3.1', title, message, evidence)
    for hint in font_hints:
        add(hint, 'SI 2.3', 'Review font style', 'This crop resembles a decorative font in the experimental synthetic-font model. Check its purpose; serif text in flowing paragraphs and meaningful emphasis are exceptions.', 'Experimental synthetic-font classifier; not a semantic font-compliance decision.')
    return findings
