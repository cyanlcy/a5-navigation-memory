"""Frozen declarative methods. Runtime never sees target masks or the companion question."""
import string
import math

CONFIGS={k:(ev,rule) for k,(ev,rule) in zip(string.ascii_uppercase,
    [(ev,rule) for ev in ('clip','identify','locate','blend') for rule in ('heading','range1','range2','range3','pair','fallback')])}
CONFIGS['Y']=('none','direct')
BASELINE='A'

def decision(row,method):
    ev,rule=CONFIGS[method]
    if rule=='direct':
        return dict(pred=row['direct']['pred'],chosen=None,calls=1)
    if ev=='clip':
        conf=row['clip'][1]-row['clip'][0]
    elif ev=='blend':
        conf=20*(row['clip'][1]-row['clip'][0])+row['identify']['scores'][1]-row['identify']['scores'][0]
    else:
        conf=row[ev]['scores'][1]-row[ev]['scores'][0]
    i=int(conf>0);v=row['views'][i];sgn=1 if v['heading']>0 else -1
    calls=int(ev!='clip')
    if rule.startswith('range'):
        # Assume distance along the camera's horizontal look axis, then add camera offset relative to finish.
        meters=float(rule[-1]);value=v['right_of_end_m']+meters*sgn
        if value:sgn=1 if value>0 else -1
    elif rule=='pair':
        closest=min(range(2),key=lambda j:abs(row['views'][j]['right_of_end_m']))
        sign_near=1 if row['views'][closest]['heading']>0 else -1
        sgn=sign_near if i==closest else -sign_near
    elif rule=='fallback' and abs(v['right_of_end_m'])>.4:
        return dict(pred=row['direct']['pred'],chosen=i,calls=calls+1)
    return dict(pred='right' if sgn>0 else 'left',chosen=i,calls=calls)

GUIDE=("evidence: clip=cosine target vs each photo; identify=VLM picks first/second photo; "
       "locate=VLM picks after comparing visual attributes; blend=20*CLIP margin + identify logit margin. "
       "turn rules: heading=use chosen photo heading; range1/2/3=estimate target lateral position from camera offset plus "
       "1/2/3m along chosen camera heading; pair=copy the nearer-to-endpoint photo heading if selected, otherwise reverse it "
       "(each route has two targets on opposite sides); fallback=use direct VLM action for displaced photos, else heading; "
       "direct=ask VLM for final turn with motion information.")
