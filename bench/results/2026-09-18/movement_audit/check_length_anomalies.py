import tarfile,json,subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
out=Path('/Users/justincheng/Documents/ChatGPT/GI/melee-wm/bench/results/2026-09-18/movement_audit')
idx=json.loads(Path('/tmp/melee-demo-assets/shards/train/index.json').read_text())['entries']
entries=[e for e in idx if abs(e['mp4_frames']-e['npz_frames'])>60]
sheet=Image.new('RGB',(384*4,350*len(entries)),'#171717');d=ImageDraw.Draw(sheet)
with tarfile.open('/tmp/melee-demo-assets/shards/train/shard-00000.tar') as tf:
 for row,e in enumerate(entries):
  n=len(e['chunk_frames']);chunks=[0,n//3,2*n//3,n-1]
  for col,ch in enumerate(chunks):
   stem=f"{e['match_id']}_c{ch:05d}";tmp=out/'anomaly-temp.mp4';tmp.write_bytes(tf.extractfile(stem+'.p0.mp4').read())
   f=180 if ch==0 else 120
   raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(tmp),'-vf',f'select=eq(n\\,{f})','-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','-'])
   image=Image.fromarray(np.frombuffer(raw,np.uint8).reshape(288,384,3))
   ss=[json.loads(l) for l in tf.extractfile(stem+'.p0.physics.jsonl')][f]
   replay=ch*240+f-123;secs=480-replay/60
   d.text((col*384+5,row*350+4),f"{stem} f{f}; expected timer ~{int(secs//60)}:{secs%60:05.2f}",fill='white')
   d.text((col*384+5,row*350+23),f"P1 dmg {ss['p1']['percent']:.0f}, P2 {ss['p2']['percent']:.0f}",fill='white')
   sheet.paste(image,(col*384,row*350+51))
sheet.save(out/'length_anomalies.png');tmp.unlink()
