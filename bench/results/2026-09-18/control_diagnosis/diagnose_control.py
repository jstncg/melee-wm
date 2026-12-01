import sys,ast,json,tarfile,torch
from pathlib import Path
from types import SimpleNamespace
from dataclasses import asdict
sys.path.insert(0,'/workspace/mira/scripts');sys.path.insert(0,'/workspace/bench')
import eval_world_model_offline as E
from mira.inference.loading import load_world_model
from mira.inference.rollout import _encode_window_actions
from mira.world_model.actions_config import ActionTensors
from mira.data.batch import VideoActionBatch
from mira.data.decode import decode_frames
from mira.data.actions import tensorize_actions,KeyVocab
from eval_utils import action_span,decode_latest
from matched_comparison import save_video
from PIL import Image,ImageDraw
OUT=Path('/workspace/results/control_diagnosis');OUT.mkdir(parents=True,exist_ok=True)
DEV=torch.device('cuda');model,cfg=load_world_model(Path('/workspace/wm-assets/wm/checkpoint.pth'),device=DEV);model.eval()
TD,ATD=model.temporal_downsampling,model.action_temporal_downsampling
NCTX=model.n_context_latents;WIN=NCTX+1;KEYS=list(model.config.actions.valid_keys)
A=SimpleNamespace(max_latents=200,steps=2,noise=0.,decode_history=4)
for file,name in [('/workspace/bench/play_server.py','Current'),('/workspace/bench/original_play_server.py','Original')]:
 tree=ast.parse(Path(file).read_text());cl=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Dream')
 exec(compile(ast.Module(body=[cl],type_ignores=[]),file,'exec'),globals());globals()[name]=Dream
loader=E._build_loader(cfg,model,clip_len=80,batch_size=1,seed=7)
seed,meta=next(iter(loader));seed=seed.to(DEV);model.codec.preprocess_batch(seed)
seeds=[('live_seed',seed,asdict(meta[0]))]
with tarfile.open('/workspace/assets/shards/test/shard-00000.tar') as tf:
 for stem in ['g00001_c00010','g00004_c00018']:
  v=decode_frames(tf.extractfile(stem+'.p0.mp4').read(),list(range(0,240,3)),frame_size=(288,384))[None].cuda()
  a=ActionTensors(config=model.config.actions,batch_size=1)
  a.key_presses=tensorize_actions(tf.extractfile(stem+'.p0.jsonl').read().splitlines(),KeyVocab(tuple(KEYS),on_unknown='error'),60,20)[None].cuda()
  a.mouse_movements=torch.zeros(1,80,2,device=DEV);a.game_mouse_sensitivity=torch.full((1,),float('nan'),device=DEV)
  b=VideoActionBatch(video=v,actions=a);model.codec.preprocess_batch(b);seeds.append((stem,b,{}))
results=[]
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
 for seedname,_seed_batch,metadata in seeds:
  runs={};report={'seed':seedname,'metadata':metadata,'arms':{},'reference_max_error':0.}
  for mode,cls in ([('current',Current),('original',Original)] if seedname=='live_seed' else [('current',Current)]):
   for arm,pressed in [('neutral',[]),('left',['P1_joy_x_neg']),('right',['P1_joy_x_pos'])]:
    torch.manual_seed(1234);dream=cls();ref=dream.z.clone();refcache=None;frames=[];last_embedding=None
    for i in range(20):
     dream.step(pressed)
     target=dream.i+WIN-2
     frames.append(decode_latest(model,dream.z,target,4)[0].float().cpu())
     batch=VideoActionBatch(video=_seed_batch.video,actions=dream.acts)
     enc=_encode_window_actions(model,model,batch,i,WIN)
     if i==0:last_embedding=enc[:,-1].float().cpu()
     if seedname=='live_seed' and mode=='current' and arm=='left':
      ref[:,i:i+WIN],refcache=model.denoise_streaming(ref[:,i:i+WIN],enc,streaming_kv_caches=refcache,n_diffusion_steps=2,noise_level=0.,schedule_type='linear')
      report['reference_max_error']=max(report['reference_max_error'],float((dream.z[:,i:i+WIN]-ref[:,i:i+WIN]).abs().max()))
    vid=torch.cat(frames);name=mode+'_'+arm
    runs[name]=(vid,last_embedding);save_video(OUT/(seedname+'_'+name+'.mp4'),vid)
    report['arms'][name]={'pixel_mae_vs_neutral':float((vid-runs[mode+'_neutral'][0]).abs().mean()),'action_embedding_max_diff_vs_neutral':float((last_embedding-runs[mode+'_neutral'][1]).abs().max())}
    del dream,ref,refcache
  sheet=Image.new('RGB',(384*len(runs),25+4*310));draw=ImageDraw.Draw(sheet)
  for c,(name,(vid,_)) in enumerate(runs.items()):
   draw.text((384*c+8,5),name,fill='white')
   for r,f in enumerate([0,9,19,39]):
    draw.text((384*c+8,25+r*310),f'{(f+1)/20:.2f}s generated',fill='white')
    sheet.paste(Image.fromarray((vid[f].clamp(0,1)*255).byte().permute(1,2,0).numpy()),(384*c,45+r*310))
  sheet.save(OUT/(seedname+'.png'));results.append(report)
  print(json.dumps(report),flush=True)
(OUT/'report.json').write_text(json.dumps(results,indent=2))
