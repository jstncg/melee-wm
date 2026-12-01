"""Read-only probe: controlled one-step action/noise effects and decoder timings."""
import sys,time,json,tarfile,statistics
from pathlib import Path
import torch
sys.path.insert(0,'/workspace/bench')
from mira.inference.loading import load_world_model
from mira.inference.rollout import _encode_window_actions
from mira.world_model.actions_config import ActionTensors
from mira.data.batch import VideoActionBatch
from mira.data.decode import decode_frames
from mira.data.actions import tensorize_actions,KeyVocab
from eval_utils import decode_latest,action_span
OUT=Path('/workspace/control-mechanism');OUT.mkdir(exist_ok=True)
model,cfg=load_world_model(Path('/workspace/wm-assets/wm/checkpoint.pth'),device=torch.device('cuda'));model.eval()
keys=list(model.config.actions.valid_keys);vocab=KeyVocab(tuple(keys));n=model.n_context_latents;win=n+1
plan=json.loads(Path('/workspace/control-plan.json').read_text())['test'];items=[]
with tarfile.open('/workspace/assets/shards/test/shard-00000.tar') as tf,torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
 for row in plan:
  start=row['start'];end=start+120;vid=[];lines=[]
  for ch in range(start//240,(end-1)//240+1):
   stem=f"{row['match']}_c{ch:05d}";lo=max(0,start-ch*240);hi=min(240,end-ch*240)
   vid.append(decode_frames(tf.extractfile(stem+'.p0.mp4').read(),list(range(lo,hi,3)),frame_size=(288,384)))
   lines.extend(tf.extractfile(stem+'.p0.jsonl').read().splitlines()[lo:hi])
  a=ActionTensors(config=model.config.actions,batch_size=1);a.key_presses=tensorize_actions(lines,vocab,60,20)[None].cuda();a.mouse_movements=torch.zeros(1,40,2,device='cuda');a.game_mouse_sensitivity=torch.full((1,),float('nan'),device='cuda')
  b=VideoActionBatch(video=torch.cat(vid)[None].cuda(),actions=a);model.codec.preprocess_batch(b);items.append((row,b,model.encode_video(b)))
 results=[]
 for idx,(row,b,real) in enumerate(items):
  lo,hi=action_span(n,model.action_temporal_downsampling);base=b.actions.key_presses.clone();runs={};stats={}
  for steps,arm,seed in [(2,'recorded',1234),(2,'repeat',1234),(2,'opposite',1234),(2,'different_noise',4321),(8,'recorded',1234),(8,'opposite',1234)]:
   k=base.clone()
   if arm=='opposite':
    neg=keys.index(f"P{row['player']}_joy_x_neg");pos=keys.index(f"P{row['player']}_joy_x_pos")
    k[:,lo:hi,neg]=1 if row['direction']>0 else 0;k[:,lo:hi,pos]=1 if row['direction']<0 else 0
   a=b.actions.clone();a.key_presses=k;enc=_encode_window_actions(model,model,VideoActionBatch(video=b.video,actions=a),0,win)
   torch.manual_seed(seed);z=torch.randn_like(real);z[:,:n]=real[:,:n]
   torch.cuda.synchronize();t=time.perf_counter();z,_=model.denoise_streaming(z,enc,streaming_kv_caches=None,n_diffusion_steps=steps,noise_level=0.,schedule_type='linear');torch.cuda.synchronize();ms=(time.perf_counter()-t)*1000
   name=f'{steps}_{arm}';runs[name]=z[:,-1].clone();stats[name]={'target_latent_mse':float((z[:,-1].float()-real[:,-1].float()).square().mean()),'changed_action_bits':int((k!=base).sum()),'first_step_with_context_ms':ms}
  assert float((runs['2_recorded']-runs['2_repeat']).abs().max())==0
  stats['action_change_rms']=float((runs['2_recorded'].float()-runs['2_opposite'].float()).square().mean().sqrt())
  stats['noise_change_rms']=float((runs['2_recorded'].float()-runs['2_different_noise'].float()).square().mean().sqrt())
  results.append({'case':idx,**row,**stats});print('CASE',json.dumps(results[-1]),flush=True)
 # Decode exactly the same real latent frames; do not change model dynamics.
 timings={};_,b,real=items[0];images={}
 for history in [1,2,4]:
  ms=[]
  for i in range(25):
   torch.cuda.synchronize();t=time.perf_counter();v=decode_latest(model,real,n,history);torch.cuda.synchronize()
   if i>=5:ms.append((time.perf_counter()-t)*1000)
  images[history]=v[0].float().cpu();timings[history]={'median_ms':statistics.median(ms),'p95_ms':sorted(ms)[18],'mae_vs_source':float((v-b.video[:,-2:]).abs().mean())}
 from PIL import Image,ImageDraw
 sheet=Image.new('RGB',(384*4,310*2),'#181818');d=ImageDraw.Draw(sheet)
 for col,(label,v) in enumerate([('Source',b.video[0,-2:].float().cpu())]+[(f'Decode history {h}',images[h]) for h in [1,2,4]]):
  for f in range(2):
   d.text((col*384+6,f*310+4),label,fill='white');sheet.paste(Image.fromarray((v[f].clamp(0,1)*255).byte().permute(1,2,0).numpy()),(col*384,f*310+20))
 sheet.save(OUT/'decoder.png');report={'cases':results,'decode_timings':timings,'note':'Teacher-forced real history, one predicted latent (0.1s). Opposite inputs alter only target player horizontal axis for the predicted latent; no counterfactual emulator truth. Timings exclude network. No training.'};(OUT/'report.json').write_text(json.dumps(report,indent=2));print('DECODE',timings,flush=True)
