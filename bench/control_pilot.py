"""Bounded control pilot: cached frozen latents, MIRA's unchanged training loss.
Run on the established GPU pod; input plan explicitly separates train and test.
"""
import json,random,time,tarfile,sys,hashlib,math
from pathlib import Path
import torch
from omegaconf import OmegaConf
from PIL import Image,ImageDraw
sys.path.insert(0,'/workspace/bench')
from mira.inference.loading import load_world_model
from mira.inference.rollout import _encode_window_actions
from mira.world_model.actions_config import ActionTensors
from mira.data.batch import VideoActionBatch
from mira.data.decode import decode_frames
from mira.data.actions import tensorize_actions,KeyVocab
from eval_utils import decode_latest
from matched_comparison import save_video

OUT=Path('/workspace/control-pilot');OUT.mkdir(exist_ok=True)
PLAN=json.loads(Path('/workspace/control-plan.json').read_text())
model,cfg=load_world_model(Path('/workspace/wm-assets/wm/checkpoint.pth'),device=torch.device('cuda'))
keys=list(model.config.actions.valid_keys);vocab=KeyVocab(tuple(keys),on_unknown='error')
rng=random.Random(20260918);torch.manual_seed(20260918)
assert all(not p.requires_grad for p in model.codec.parameters())

def codec_hash():
 h=hashlib.sha256()
 for k,v in model.codec.state_dict().items():
  h.update(k.encode());h.update(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
 return h.hexdigest()

def make_actions(k):
 a=ActionTensors(config=model.config.actions,batch_size=k.shape[0]);a.key_presses=k.cuda();a.mouse_movements=torch.zeros(*k.shape[:2],2,device='cuda');a.game_mouse_sensitivity=torch.full((k.shape[0],),float('nan'),device='cuda');return a

def read_window(tf,row,frames,preprocess=True):
 start=row['start'];end=start+frames*3;chunks=[];lines=[]
 for ci in range(start//240,(end-1)//240+1):
  stem=f"{row['match']}_c{ci:05d}";lo=max(start-ci*240,0);hi=min(end-ci*240,240)
  chunks.append(decode_frames(tf.extractfile(stem+'.p0.mp4').read(),list(range(lo,hi,3)),frame_size=(288,384)))
  lines.extend(tf.extractfile(stem+'.p0.jsonl').read().splitlines()[lo:hi])
 v=torch.cat(chunks)[None].cuda();k=tensorize_actions(lines,vocab,60,20)[None];assert v.shape[1]==frames==k.shape[1]
 b=VideoActionBatch(video=v,actions=make_actions(k))
 if preprocess:model.codec.preprocess_batch(b)
 return b

def cache_windows(rows,shard,frames):
 items=[];model.eval()
 with tarfile.open(shard) as tf,torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
  for i,row in enumerate(rows):
   b=read_window(tf,row,row.get('frames',frames));z=model.encode_video(b).detach().cpu()
   items.append({'z':z,'keys':b.actions.key_presses.cpu(),'video':b.video.cpu() if frames>40 else None,'row':row})
   if i%32==0:print('encoded',i,'/',len(rows),flush=True)
 return items

before_codec=codec_hash()
if (OUT/'train_cache.pt').exists():
 train=torch.load(OUT/'train_cache.pt',weights_only=True);assert [x['row'] for x in train]==PLAN['train']
else:
 train=cache_windows(PLAN['train'],'/workspace/train-shard-00000.tar',40);torch.save(train,OUT/'train_cache.pt')
test=cache_windows(PLAN['test'],'/workspace/assets/shards/test/shard-00000.tar',64)
print('ENCODING_DONE',flush=True)

@torch.no_grad()
def evaluate(label):
 model.eval();metrics=[]
 with torch.autocast('cuda',dtype=torch.bfloat16):
  for idx,item in enumerate(test):
   torch.manual_seed(1234);real=item['z'].cuda();z=torch.randn_like(real);n=model.n_context_latents;win=n+1;z[:,:n]=real[:,:n];cache=None;frames=[]
   b=VideoActionBatch(video=item['video'].cuda(),actions=make_actions(item['keys']))
   for i in range(min(12,real.shape[1]-n)):
    enc=_encode_window_actions(model,model,b,i,win)
    z[:,i:i+win],cache=model.denoise_streaming(z[:,i:i+win],enc,streaming_kv_caches=cache,n_diffusion_steps=2,noise_level=0.,schedule_type='linear')
    frames.append(decode_latest(model,z,i+win-1,4)[0].float().cpu())
   pred=torch.cat(frames);source=item['video'][0,n*2:n*2+len(pred)].float()
   save_video(OUT/f'{idx}_{label}.mp4',pred);torch.save(pred,OUT/f'{idx}_{label}.pt')
   if label=='baseline':
    codec=torch.cat([decode_latest(model,real,n+i,4)[0].float().cpu() for i in range(len(pred)//2)])
    torch.save(source,OUT/f'{idx}_source.pt');torch.save(codec,OUT/f'{idx}_codec.pt')
    save_video(OUT/f'{idx}_source.mp4',source)
   metrics.append({'case':idx,**item['row'],'generated_frames':len(pred),'pixel_mae':float((pred-source).abs().mean())})
   print('eval',label,idx,metrics[-1]['pixel_mae'],flush=True)
 (OUT/f'{label}.json').write_text(json.dumps(metrics,indent=2));return metrics

baseline=json.loads((OUT/'baseline.json').read_text()) if (OUT/'baseline.json').exists() else evaluate('baseline')
model.train();model.codec.eval()
# Normal forward takes uint8 and preprocesses once; cached encoding starts
# after that preprocessing. Compare equal latents and equal loss randomness.
with tarfile.open('/workspace/train-shard-00000.tar') as tf:
 b=read_window(tf,PLAN['train'][0],40,preprocess=False)
 with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
  normalized=b.clone();model.codec.preprocess_batch(normalized);fresh=model.encode_video(normalized);latent_delta=float((fresh-train[0]['z'].cuda()).abs().max());assert latent_delta<1e-6,latent_delta
  states={}
  def capture_rng(module,args):
   states['cpu']=torch.get_rng_state();states['cuda']=torch.cuda.get_rng_state()
  hook=model.action_encoder.register_forward_pre_hook(capture_rng)
  torch.manual_seed(733);direct=model(b)['loss_total'];hook.remove()
  torch.set_rng_state(states['cpu']);torch.cuda.set_rng_state(states['cuda']);off=model.action_temporal_downsampling-1
  enc=model.action_encoder(make_actions(train[0]['keys']).slice_time(off,model.n_action_steps+off))
  cached=model.diffusion_loss(train[0]['z'].cuda(),enc)['loss_total']
 delta=float((direct-cached).abs());print('CACHE_EQUIVALENCE',delta,'latent_delta',latent_delta,flush=True);assert delta<1e-6,delta
 del direct,cached,enc,b,fresh

optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-5,betas=(.9,.99),weight_decay=.1)
start=time.monotonic();history=[]
# Exactly one movement and one ordinary window per batch.
groups=[[i for i,x in enumerate(PLAN['train']) if x['kind']==kind] for kind in ['movement','ordinary']]
for step in range(300):
 if time.monotonic()-start>720:print('TRAIN_TIME_CAP',flush=True);break
 ids=[rng.choice(g) for g in groups];z=torch.cat([train[i]['z'] for i in ids]).cuda();a=make_actions(torch.cat([train[i]['keys'] for i in ids]))
 lr=1e-5*min((step+1)/20,1)*(.1+.9*(1+math.cos(math.pi*step/300))/2)
 for g in optimizer.param_groups:g['lr']=lr
 optimizer.zero_grad(set_to_none=True)
 with torch.autocast('cuda',dtype=torch.bfloat16):
  off=model.action_temporal_downsampling-1;enc=model.action_encoder(a.slice_time(off,model.n_action_steps+off));loss=model.diffusion_loss(z,enc)['loss_total']
 if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss: stop pilot')
 loss.backward();norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True);optimizer.step()
 record={'step':step+1,'loss':float(loss.detach()),'grad_norm':float(norm),'lr':lr,'elapsed_seconds':time.monotonic()-start};history.append(record)
 if step<10 or (step+1)%25==0:print('TRAIN',json.dumps(record),flush=True)
 if step==9 and record['elapsed_seconds']/10*300>720:print('WARNING projected training exceeds cap; will stop at 12 minutes',flush=True)
assert codec_hash()==before_codec,'Frozen codec changed'
(OUT/'training.json').write_text(json.dumps({'cache_equivalence_error':delta,'codec_sha256_unchanged':before_codec,'steps':history,'settings':{'max_steps':300,'train_time_cap_seconds':720,'peak_lr':1e-5,'batch_size':2,'ema':False}},indent=2))
OmegaConf.save(cfg,OUT/'world_model_config.yaml');model.save_checkpoint(OUT/'checkpoint.pth',extra_data={'pilot_steps':len(history)})
del optimizer,loss,enc,z,a;torch.cuda.empty_cache()
candidate=evaluate('candidate')
for idx in range(len(test)):
 names=['source','codec','baseline','candidate'];vs=[torch.load(OUT/f'{idx}_{n}.pt',weights_only=True) for n in names]
 save_video(OUT/f'{idx}_comparison.mp4',torch.cat(vs,dim=3))
 sheet=Image.new('RGB',(384*4,315*3+25),'#171717');d=ImageDraw.Draw(sheet)
 for c,(name,v) in enumerate(zip(names,vs)):
  d.text((c*384+6,5),name,fill='white')
  for r,f in enumerate([0,10,min(22,len(v)-1)]):
   d.text((c*384+6,28+r*315),f'{(f+1)/20:.2f}s generated',fill='white');sheet.paste(Image.fromarray((v[f].clamp(0,1)*255).byte().permute(1,2,0).numpy()),(c*384,49+r*315))
 sheet.save(OUT/f'{idx}_comparison.png')
(OUT/'DONE').write_text('Training and paired evaluation completed; visual review required.\n');print('DONE',flush=True)
