import sys,json,tarfile
from pathlib import Path
import torch
from PIL import Image,ImageDraw
sys.path.insert(0,'/workspace/mira/scripts');sys.path.insert(0,'/workspace/bench')
from mira.inference.loading import load_world_model
from mira.inference.rollout import _encode_window_actions
from mira.world_model.actions_config import ActionTensors
from mira.data.batch import VideoActionBatch
from mira.data.decode import decode_frames
from mira.data.actions import tensorize_actions,KeyVocab
from eval_utils import decode_latest,action_span
from matched_comparison import save_video
out=Path('/workspace/results/movement_model_check');out.mkdir(parents=True,exist_ok=True)
model,cfg=load_world_model(Path('/workspace/wm-assets/wm/checkpoint.pth'),device=torch.device('cuda'));model.eval()
keys=list(model.config.actions.valid_keys);stem='g00006_c00013';nctx=model.n_context_latents;win=nctx+1
with tarfile.open('/workspace/assets/shards/test/shard-00000.tar') as tf:
 video=decode_frames(tf.extractfile(stem+'.p0.mp4').read(),list(range(0,240,3)),frame_size=(288,384))[None].cuda()
 actions=tensorize_actions(tf.extractfile(stem+'.p0.jsonl').read().splitlines(),KeyVocab(tuple(keys),on_unknown='error'),60,20)[None].cuda()
a=ActionTensors(config=model.config.actions,batch_size=1);a.key_presses=actions;a.mouse_movements=torch.zeros(1,80,2,device='cuda');a.game_mouse_sensitivity=torch.full((1,),float('nan'),device='cuda')
b=VideoActionBatch(video=video,actions=a);model.codec.preprocess_batch(b);video=b.video
report={'clip':stem,'context_frames':nctx*2,'generated_frames':28,'arms':{},'note':'All controls except P1 horizontal direction remain recorded. Equal noise seed per arm. Pixel error is not a control-success metric.'}
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
 encoded=model.encode_video(b).clone();source=video[0,nctx*2:nctx*2+28].float().cpu()
 # preprocess_batch changes video to the codec range; restore source for display if needed.
 print('video range',float(video.min()),float(video.max()),flush=True)
 # matched_comparison uses preprocessed batch video as source; inspect its transform separately.
 runs={}
 for name in ['recorded','neutral_horizontal','opposite_horizontal']:
  torch.manual_seed(1234);z=torch.randn_like(encoded);z[:,:nctx]=encoded[:,:nctx];cache=None;frames=[]
  ac=ActionTensors(config=model.config.actions,batch_size=1);ac.key_presses=actions.clone();ac.mouse_movements=a.mouse_movements;ac.game_mouse_sensitivity=a.game_mouse_sensitivity
  lo,_=action_span(nctx,model.action_temporal_downsampling)
  ix=[keys.index('P1_joy_x_neg'),keys.index('P1_joy_x_pos')]
  if name=='neutral_horizontal': ac.key_presses[:,lo:,ix]=0
  if name=='opposite_horizontal': ac.key_presses[:,lo:,ix]=ac.key_presses[:,lo:,ix[::-1]].clone()
  batch=VideoActionBatch(video=video,actions=ac)
  for i in range(14):
   enc=_encode_window_actions(model,model,batch,i,win)
   z[:,i:i+win],cache=model.denoise_streaming(z[:,i:i+win],enc,streaming_kv_caches=cache,n_diffusion_steps=2,noise_level=0.,schedule_type='linear')
   frames.append(decode_latest(model,z,i+win-1,4)[0].float().cpu())
  runs[name]=torch.cat(frames);save_video(out/(name+'.mp4'),runs[name]);print(name,'done',flush=True)
 codec=torch.cat([decode_latest(model,encoded,nctx+i,4)[0].float().cpu() for i in range(14)])
 runs={'source':source,'codec':codec,**runs}
 for name,v in runs.items():
  save_video(out/(name+'.mp4'),v)
  report['arms'][name]={'pixel_mae_vs_source':float((v-source).abs().mean())}
 sheet=Image.new('RGB',(384*len(runs),4*315+25),'#171717');d=ImageDraw.Draw(sheet)
 for c,(name,v) in enumerate(runs.items()):
  d.text((c*384+6,5),name,fill='white')
  for r,f in enumerate([0,8,16,26]):
   d.text((c*384+6,28+r*315),f'source frame {(nctx*2+f)*3}',fill='white')
   sheet.paste(Image.fromarray((v[f].clamp(0,1)*255).byte().permute(1,2,0).numpy()),(c*384,49+r*315))
 sheet.save(out/'comparison.png');(out/'report.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
