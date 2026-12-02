"""Collect multiple physically verified routes per room, reusing rendered pose visibility.

The continuous trajectory and final-instance checks follow build_crossing_routes.py.
"""
import argparse, functools, hashlib, json, math, random, time
from pathlib import Path
from collections import Counter
from PIL import Image
from ai2thor.controller import Controller
from ai2thor.platform import CloudRendering
from build_crossing_routes import CELL, DIRECTIONS, SIGNS, SKIP, project, shortlist, snap

BASE=Path(__file__).resolve().parents[1]/'experiment2'/'expanded'
def collect(scene,mode,ordinal,layout):
    room=int(scene.removeprefix("FloorPlan"))
    root=BASE/"bank"/mode/scene/f"layout{layout}"
    root.mkdir(parents=True,exist_ok=True)
    journal=root/"complete.json"
    if journal.exists():return
    seed=734291+room*123+layout*1907
    rng=random.Random(seed)
    ctl=Controller(scene=scene,gridSize=.1,fieldOfView=65,width=500,height=500,renderInstanceSegmentation=True,
                   renderDepthImage=False,visibilityDistance=10,platform=CloudRendering)
    try:
        if layout:
            ctl.step(action="InitialRandomSpawn",randomSeed=seed,forceVisible=True,numPlacementAttempts=5,placeStationary=True,raise_for_failure=True)
        objects={o["objectId"]:o["position"] for o in ctl.last_event.metadata["objects"] if o["objectType"] not in SKIP}
        available=ctl.step(action="GetReachablePositions",raise_for_failure=True).metadata["actionReturn"]
        y=available[0]["y"]
        grid={(round(p["x"]*10),round(p["z"]*10)) for p in available}
        def teleport_abs(pos,angle,head):
            return ctl.step(action="Teleport",position=dict(x=pos[0],y=y,z=pos[1]),rotation=dict(x=0,y=angle%360,z=0),horizon=head,standing=True)
        @functools.lru_cache(maxsize=12000)
        def get_abs(pos,angle,head):
            event=teleport_abs(pos,angle,head)
            return snap(event) if event.metadata["lastActionSuccess"] else None
        rejects=Counter();accepted=Counter();seen=set();seen_pair=Counter();attempts=0
        for wanted_flip,sign in [(True,1),(True,-1),(False,1)]:
          checked=0
          for x,z,yaw,n,far_side,far_yaw,near_yaw,m in shortlist(grid,objects,rng,wanted_flip,sign):
            if checked>=520 or accepted[(wanted_flip,sign)]>=(5 if wanted_flip else 3):break
            checked+=1;attempts+=1
            slot=attempts
            axis=DIRECTIONS[(yaw+90)%360]
            end=(x/10,z/10)
            forward=DIRECTIONS[yaw]
            far=tuple(round(c+far_side*n*CELL*a+m*CELL*b,3) for c,a,b in zip(end,axis,forward))
            far_first=(ordinal+checked)%2==0
            pitch=(0,30,30)[attempts%3]
            near_pitch=(0,30)[attempts%2]
            signature=(x,z,yaw,far)
            if signature in seen:continue
            def teleport(pos,d,head):return teleport_abs(pos,yaw+90*d,head)
            def get(pos,d,head):return get_abs(pos,(yaw+90*d)%360,head)
            near=get(end,near_yaw,near_pitch)
            front=get(end,0,0);up=get(end,0,-30)
            turns=[get(end,-1,0),get(end,1,0)]
            if not all([near,front,up,*turns]):rejects['pose']+=1;continue
            def visible_types(view):return {k.split('|')[0] for k,v in view['counts'].items() if v}
            bad=visible_types(front)|visible_types(up)
            t=near_yaw==1
            potential={k for k,v in near['counts'].items() if k in objects and v>=500 and turns[int(t)]['counts'].get(k,0)>=500 and k.split('|')[0] not in (bad|visible_types(turns[int(not t)]))}
            if not potential:rejects['near']+=1;continue
            far_view=get(far,far_yaw,pitch)
            if not far_view:continue
            probe=[far_view,near,front,up,*turns]
            def choose(frames):
                photos=frames[:2]; front=frames[2:4]; turns=frames[4:]
                selected=[]
                for j,orientation in enumerate((far_yaw,near_yaw)):
                    label=-orientation if (j==0 and wanted_flip) else orientation
                    valid=turns[int(label==1)]['counts']
                    other=turns[int(label==-1)]
                    opts=[]
                    for key,count in photos[j]['counts'].items():
                        if key not in objects:continue
                        px=valid.get(key,0)
                        if min(px,count)<500:continue
                        category=key.split('|')[0]
                        if any(any(k.split('|')[0]==category and v for k,v in frame['counts'].items()) for frame in [*front,other,photos[1-j]]):continue
                        if (project(objects[key],end,axis)*label<=.15):continue
                        opts.append((min(count,px),key,label))
                    if not opts:return None
                    selected.append(max(opts))
                return selected if selected[0][2]!=selected[1][2] else None
            pre=choose(probe)
            if not pre:rejects['visibility']+=1;continue
            pair=tuple(r[1] for r in pre)
            if seen_pair[(wanted_flip,sign,pair)]>=2:continue
            # Replay a continuous trajectory. The only teleport is to its start.
            event=teleport(far if far_first else end,0,0)
            if not event.metadata['lastActionSuccess']:continue
            log=[];photos={}; evidence={}
            def record(action,e):
                pose=e.metadata['agent']
                log.append(dict(action=action,position=pose['position'],yaw=pose['rotation']['y'],pitch=pose['cameraHorizon']))
            record('start',event)
            def step(action,**kw):
                e=ctl.step(action=action,**kw)
                if not e.metadata['lastActionSuccess']:raise ValueError('blocked')
                record(action,e);return e
            def rotate(d):return step('RotateRight' if d>0 else 'RotateLeft',degrees=90)
            def shot(name,d,p):
                e=rotate(d)
                if p:e=step('LookDown',degrees=p)
                photos[name]=snap(e,True)
                evidence[name]=len(log)-1
                if p:step('LookUp',degrees=p)
                rotate(-d)
            def leg(name,magnitude):
                for _ in range(abs(magnitude)):step(name,moveMagnitude=CELL)
            def to_far():
                leg('MoveRight' if far_side>0 else 'MoveLeft',n)
                leg('MoveAhead' if m>0 else 'MoveBack',m)
            def to_end():
                leg('MoveBack' if m>0 else 'MoveAhead',m)
                leg('MoveLeft' if far_side>0 else 'MoveRight',n)
            try:
                if far_first:
                    shot('far',far_yaw,pitch);to_end();shot('near',near_yaw,near_pitch)
                else:
                    shot('near',near_yaw,near_pitch);to_far();shot('far',far_yaw,pitch);to_end()
                recent1=snap(step('Pass'),True); recent2=snap(step('LookUp',degrees=30),True)
                current=snap(step('LookDown',degrees=30),True)
                tleft=snap(rotate(-1),True);rotate(1);tright=snap(rotate(1),True)
            except ValueError:
                rejects['walk']+=1;continue
            final=current['pose']['position']
            if math.hypot(final['x']-end[0],final['z']-end[1])>.06:rejects['endpoint']+=1;continue
            shots=[photos['far'],photos['near']]
            actual=choose([*shots,current,recent2,tleft,tright])
            if not actual:rejects['replay']+=1;continue
            names=sorted(evidence,key=evidence.get)
            dest=root/str(slot);dest.mkdir(exist_ok=True)
            pub=[];qs=[]
            for i,name in enumerate(names):
                shot_idx=['far','near'].index(name);_,oid,sgn=actual[shot_idx]
                cat=oid.split('|')[0]
                def cat_px(f):return sum(v for k,v in f['counts'].items() if k.split('|')[0]==cat)
                assert not any(cat_px(f) for f in [recent1,recent2,current])
                photos[name]['rgb'].save(dest/f'old{i}.png')
                pose=photos[name]['pose'];delta=project(pose['position'],end,axis)
                pyaw=(round(pose['rotation']['y'])-yaw+180)%360-180
                pub.append(dict(step=evidence[name],heading=pyaw,pitch=round(pose['cameraHorizon']),right_of_end_m=round(delta,2),forward_of_end_m=round(project(pose['position'],end,forward),2)))
                qs.append(dict(target=cat,instance=oid,evidence=i,label=SIGNS[sgn],relation='same' if sgn*pyaw>0 else 'cross',
                               old_px=[cat_px(photos[a]) for a in names],end_turn_px=[cat_px(tleft),cat_px(tright)],
                               recent_px=[cat_px(f) for f in [recent1,recent2,current]]))
            for name,shotval in [('current',current),('turned_left',tleft),('turned_right',tright)]:
                shotval['rgb'].save(dest/f'{name}.png')
            (dest/'case.json').write_text(json.dumps(dict(scene=scene,layout=layout,slot=slot,views=pub,questions=qs,actions=log[:-3],
                 turn_verification=log[-3:],attempts=attempts,rejects=rejects),indent=2))
            accepted[(wanted_flip,sign)]+=1
            seen.add(signature);seen_pair[(wanted_flip,sign,pair)]+=1
        journal.write_text(json.dumps(dict(scene=scene,layout=layout,attempts=attempts,accepted={str(k):v for k,v in accepted.items()},rejects=rejects)))
        print(mode,scene,layout,sum(accepted.values()),attempts,flush=True)
    finally:ctl.stop()

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("split");ap.add_argument("scene",type=int);ap.add_argument("layout",type=int)
    args=ap.parse_args();collect(f"FloorPlan{args.scene}",args.split,args.scene,args.layout)
