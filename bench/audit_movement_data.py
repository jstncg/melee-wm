"""CPU-only audit of packaged Melee movement supervision; no model or training changes.
Action-state IDs 14..23: standing/walk/turn/dash/run/brake, from libmelee enums.py.
"""
import argparse, collections, json, tarfile
from pathlib import Path
import numpy as np


def audit(shard, index):
    entries=json.loads(index.read_text())['entries']
    lengths=collections.Counter(e['mp4_frames']-e['npz_frames'] for e in entries)
    result={'shard':str(shard),'index_matches':len(entries),'render_minus_replay_frames':dict(sorted(lengths.items())), 'chunks':0,'frames':0,'player_orders':collections.Counter(),'pooled_horizontal_slots':0,'opposite_horizontal_slots':0,'runs':[], 'shard_matches':[], 'large_length_mismatches':[{'match_id':e['match_id'],'shard':e['shard'],'source':e['source'],'extra_video_frames':e['mp4_frames']-e['npz_frames']} for e in entries if abs(e['mp4_frames']-e['npz_frames'])>60]}
    candidates=[]
    with tarfile.open(shard) as tf:
        for member in tf:
            if not member.name.endswith('.p0.jsonl'):continue
            stem=member.name.removesuffix('.p0.jsonl')
            keys=[set(json.loads(l)['keys']) for l in tf.extractfile(member)]
            states=[json.loads(l) for l in tf.extractfile(stem+'.p0.physics.jsonl')]
            meta=json.load(tf.extractfile(stem+'.meta.json'))
            assert len(keys)==len(states)==240,(stem,len(keys),len(states))
            result['chunks']+=1;result['frames']+=len(keys)
            if meta['match_id'] not in result['shard_matches']:result['shard_matches'].append(meta['match_id'])
            result['player_orders'][str([(p['port'],p['character']) for p in meta['players']])]+=1
            for p in [1,2]:
                prefix=f'P{p}_'; neg=prefix+'joy_x_neg';pos=prefix+'joy_x_pos'
                dx=np.diff([s[f'p{p}']['x'] for s in states])
                active=[{k for k in ks if k.startswith(prefix)} for ks in keys]
                for i in range(0,len(keys),3):
                    pooled=set.union(*keys[i:i+3]);result['pooled_horizontal_slots']+=1
                    result['opposite_horizontal_slots']+=int(neg in pooled and pos in pooled)
                for direction,key in [(-1,neg),(1,pos)]:
                    eligible=[a=={key} and not s[f'p{p}']['airborne'] and 14<=s[f'p{p}']['action_state']<=23 for a,s in zip(active,states)]
                    start=None
                    for t,ok in enumerate(eligible+[False]):
                        if ok and start is None:start=t
                        elif not ok and start is not None:
                            if t-start>=12:
                                # Filter eligibility by inputs and state, NOT displacement direction.
                                displacement=states[t-1][f'p{p}']['x']-states[start][f'p{p}']['x']
                                run={'stem':stem,'player':p,'port':meta['players'][p-1]['port'],'character':meta['players'][p-1]['character'],'direction':direction,'start':start,'end_exclusive':t,'frames':t-start,'dx':round(displacement,3),'direction_agrees':bool(displacement*direction>0.5),'stationary':abs(displacement)<=0.5,'frame_direction_agreement':float(np.mean(dx[start:t-1]*direction>0.01)),'x_start':states[start][f'p{p}']['x'],'x_end':states[t-1][f'p{p}']['x'],'y_start':states[start][f'p{p}']['y'],'y_end':states[t-1][f'p{p}']['y']}
                                other=3-p
                                other_dx=states[t-1][f'p{other}']['x']-states[start][f'p{other}']['x']
                                run['other_player_direction_agrees']=bool(other_dx*direction>0.5)
                                candidates.append(run)
                            start=None
    result['player_orders']=dict(result['player_orders']);result['runs']=candidates
    result['summary']={'eligible_runs':len(candidates),'other_player_direction_agrees':sum(r['other_player_direction_agrees'] for r in candidates),'direction_agrees':sum(r['direction_agrees'] for r in candidates),'stationary':sum(r['stationary'] for r in candidates),'opposite_displacement':sum(not r['direction_agrees'] and not r['stationary'] for r in candidates),'eligible_seconds':sum(r['frames'] for r in candidates)/60,'by_player_direction':dict(collections.Counter(f"P{r['player']} {'left' if r['direction']<0 else 'right'}" for r in candidates))}
    # Longest eligible interval for each player/direction, without ranking by outcome.
    result['visual_checks']=[max((r for r in candidates if r['player']==p and r['direction']==d),key=lambda r:r['frames'],default=None) for p in [1,2] for d in [-1,1]]
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    for split in ['train','test']:
        result=audit(a.data/split/'shard-00000.tar',a.data/split/'index.json')
        (a.out/(split+'.json')).write_text(json.dumps(result,indent=2)+'\n')
        print(split,json.dumps({k:result[k] for k in ['chunks','frames','render_minus_replay_frames','opposite_horizontal_slots','pooled_horizontal_slots','summary','visual_checks']}),flush=True)
