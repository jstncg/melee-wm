import json,tarfile,subprocess,io
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
out=Path('/Users/justincheng/Documents/ChatGPT/GI/melee-wm/bench/results/2026-09-18/movement_audit')
for split in ['train','test']:
 r=json.loads((out/(split+'.json')).read_text())
 with tarfile.open('/tmp/melee-demo-assets/shards/'+split+'/shard-00000.tar') as tf:
  for c,run in enumerate(r['visual_checks']):
   stem=run['stem']; clip=out/(split+'_'+stem+'.mp4');clip.write_bytes(tf.extractfile(stem+'.p0.mp4').read())
   frames=subprocess.check_output(['ffmpeg','-v','error','-i',str(clip),'-f','rawvideo','-pix_fmt','rgb24','-'])
   video=np.frombuffer(frames,np.uint8).reshape(-1,288,384,3)
   st=[json.loads(l) for l in tf.extractfile(stem+'.p0.physics.jsonl')]
   ids=[max(0,run['start']-6),run['start'],(run['start']+run['end_exclusive'])//2,run['end_exclusive']-1]
   sheet=Image.new('RGB',(4*384,355),'#161616');d=ImageDraw.Draw(sheet)
   d.text((8,6),f"{split} {stem} P{run['player']} (port {run['port']}) {'LEFT' if run['direction']<0 else 'RIGHT'}; held frames {run['start']}..{run['end_exclusive']-1}",fill='white')
   for i,t in enumerate(ids):
    s=st[t][f"p{run['player']}"];d.text((i*384+8,26),f"frame {t}: x={s['x']:.1f}, y={s['y']:.1f}, state={s['action_state']:.0f}",fill='white')
    sheet.paste(Image.fromarray(video[t]),(i*384,57))
   sheet.save(out/(split+'_'+str(c)+'.png'))
 print(split,'rendered',flush=True)
