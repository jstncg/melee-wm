"""Write a small playback page for matched source/codec/prediction evidence."""
import argparse
import json
from pathlib import Path

ROOT=Path(__file__).parent/'results/2026-09-17/matched'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=ROOT);args=ap.parse_args()
    root=args.root
    selection=json.loads((root/'selection.json').read_text())['clips']
    result_path=root/'comparison.json'
    duration=json.loads(result_path.read_text())['clips'][0].get('duration_seconds',4) if result_path.exists() else 4
    labels=json.loads((root/'alignment.json').read_text())['player_labels']
    # Fixed source-selected regions at prediction onset; never follow generated fighters.
    crops={'g00001_c00010':[70,110,200,105],'g00003_c00011':[100,145,180,80],'g00004_c00018':[65,95,165,105]}
    sections=[]
    options=''.join(f'<option value="{i}">Clip {i+1}</option>' for i in range(len(selection)))
    for i,c in enumerate(selection):
        name=c['stem']; players=labels[name]
        sections.append(f'''<section data-stem="{name}" data-crop='{json.dumps(crops[name])}'>
<h2>Clip {i+1}: P1 {players['P1']} · P2 {players['P2']}</h2>
<p class="sub">Held-out match {c['match_id']}, chunk {c['chunk']}. Both players were grounded at the seed boundary.</p>
<div class="columns"><b>Original gameplay</b><b>Codec reconstruction</b><b>Generated continuation · 2 steps</b></div>
<video controls preload="auto" src="{name}/comparison.mp4"></video>
<output>Loading…</output><pre class="inputs">Loading recorded inputs…</pre><button class="back">Back 0.05 s</button> <button class="next">Forward 0.05 s</button> <button class="onset">Prediction starts at 1.90 s</button>
<p>Enlarged combat area, using the same fixed source-selected crop in each column. Fighters may leave this crop; the full frames above remain visible.</p>
<canvas width="1152" height="256"></canvas>
<details><summary>Additional diagnostics and source metadata</summary>
<p><a href="{name}/contact_sheet.png">Five-column contact sheet: original, codec, 2-step rollout, 4-step rollout, fresh real-history prediction</a></p>
<p>The fresh real-history diagnostic receives real context at every step. It is not an autonomous rollout and must not be presented as one. Four sampling steps change inference effort, not training.</p>
<p><a href="{name}/dream4.mp4">4-step rollout</a> · <a href="{name}/real_history2.mp4">Fresh real-history diagnostic</a> · <a href="{name}/comparison.json">Exact inputs and measurements</a></p>
</details></section>''')
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Melee — matched comparisons</title>
<script>if(new URLSearchParams(location.search).has('present'))document.documentElement.classList.add('present');</script><style>
body{background:#151719;color:#eee;font:16px/1.55 system-ui;max-width:1200px;margin:32px auto;padding:0 20px}h1{font-size:30px}h2{font-size:22px}section{margin:42px 0 60px}.columns{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:20px;text-align:center}.sub{color:#bcc7cf}video,canvas{display:block;width:100%;background:#000}canvas{margin:14px 0}output{display:block;padding:12px;background:#252b30;white-space:pre-wrap}button{font:inherit;padding:8px 12px;margin-top:10px;cursor:pointer}a{color:#8bd7d0}summary{cursor:pointer}details{padding:14px 0}
.present body{max-width:1240px;margin:24px auto;font-size:14px}
.present body>h1,.present body>p,.present section>p,.present section>details,.present .inputs{display:none}
.present section{margin:24px 0}.present section:not(.selected){display:none}
.present h2{font-size:15px;font-weight:500;color:#a9afb5;margin:0 0 12px}
.present .columns{margin-top:12px;font-size:14px;font-weight:500}
.present output{background:transparent;padding:10px 0;font-size:13px;color:#b8bec4}
.present canvas{display:none}
.present button{font-size:13px;background:#232629;border:1px solid #3a3f43;border-radius:6px;color:#ddd}
.presentation-nav{display:none}.present .presentation-nav{display:flex;justify-content:space-between;align-items:center;color:#a9afb5}
.presentation-nav select{background:#232629;color:#ddd;border:1px solid #3a3f43;border-radius:6px;padding:6px 10px;font:inherit}.presentation-nav strong{font-size:22px;color:#eee;font-weight:500}.presentation-nav a{color:#a9afb5;text-decoration:none;margin-left:20px}
</style><nav class="presentation-nav"><strong>Melee / comparison</strong><span><select id="clip-picker" aria-label="Clip">'''+options+'''</select><a href="/play.html">Live demo</a><a href="review.html">Full notes</a></span></nav><h1>Same footage. Same inputs. Where does the error enter?</h1>
<p><strong>Result: blur starts in the codec, but autonomous prediction adds substantial drift.</strong> Across these three clips, four sampling steps did not consistently improve the result. Fresh real context greatly reduced prediction error, but that diagnostic is not autonomous generation. <a href="README.md">Results and limitations</a></p>
<p>Every column shows the same source timestamp. The middle reconstructs real footage; the right uses 1.9 seconds of real context and then predicts 2.1 seconds using the actual recorded inputs. No actions are repeated and no intervention is applied.</p>
<p>This is a diagnostic recording, not live play. The inputs below are the recorded 20 Hz action rows; each generated latent uses two rows. OR pooling can merge opposite directions within a row. Scrub to 1.90 s, then step forward. Compare fighter position and shape separately. <a href="../review.html">Earlier experiments</a> · <a href="alignment.json">Alignment checks</a></p>
'''+''.join(sections)+r'''<script>
const vids=[...document.querySelectorAll('video')];
const sections=[...document.querySelectorAll('section')];sections[0].classList.add('selected');
document.getElementById('clip-picker').onchange=e=>{vids.forEach(v=>v.pause());sections.forEach((s,i)=>s.classList.toggle('selected',i===Number(e.target.value)))};
for(const s of document.querySelectorAll('section')){
 const v=s.querySelector('video'),canvas=s.querySelector('canvas'),ctx=canvas.getContext('2d'),out=s.querySelector('output'),crop=JSON.parse(s.dataset.crop);
 let data=null;const inputs=s.querySelector('.inputs');inputs.style.whiteSpace='pre-wrap';
 function draw(){if(v.readyState<2)return;const f=Math.floor(v.currentTime*20+1e-4);out.textContent=document.documentElement.classList.contains('present') ? `${v.currentTime.toFixed(2)} s · ${f<38?'Recorded context':'Model prediction'} · recorded inputs` : `Video ${v.currentTime.toFixed(2)} s · ${f<38?'REAL CONTEXT (right column reconstructed)':'GENERATED — '+Math.max(0,v.currentTime-1.9).toFixed(2)+' s after seed'}`;
  if(data){const row=Math.min(f,data.actions_20hz.length-1);inputs.textContent=`Recorded input row ${row} · source frame ${data.source_frame_indices[row]}\n`+['P1','P2'].map(p=>p+': '+(data.action_keys.filter((k,i)=>k.startsWith(p+'_')&&data.actions_20hz[row][i]).map(k=>k.slice(3)).join(', ')||'neutral')).join('\n')}
  ctx.clearRect(0,0,1152,256);for(let col=0;col<3;col++){const h=384*crop[3]/crop[2];ctx.drawImage(v,col*384+crop[0],crop[1],crop[2],crop[3],col*384,(256-h)/2,384,h)}}
 function frame(){draw();if(!v.paused&&!v.ended)v.requestVideoFrameCallback(frame)}
 v.addEventListener('play',()=>{vids.filter(x=>x!==v).forEach(x=>x.pause());v.requestVideoFrameCallback(frame)});
 for(const event of ['loadeddata','seeked','timeupdate'])v.addEventListener(event,draw);
 function seek(t){v.pause();v.currentTime=Math.max(0,Math.min(v.duration||0,Math.round(t*1000)/1000))}
 s.querySelector('.back').onclick=()=>seek(v.currentTime-0.05);s.querySelector('.next').onclick=()=>seek(v.currentTime+0.05);s.querySelector('.onset').onclick=()=>seek(1.9);
 // Enable accurate seeking on Python's basic static server without Range support.
 fetch(v.getAttribute('src')).then(r=>{if(!r.ok)throw Error('Recording unavailable');return r.blob()}).then(b=>{v.src=URL.createObjectURL(b);v.load()}).catch(e=>out.textContent=e.message);
 fetch(s.dataset.stem+'/comparison.json').then(r=>{if(!r.ok)throw Error('Inputs unavailable');return r.json()}).then(d=>{data=d;draw()}).catch(e=>inputs.textContent=e.message);
}
</script></html>'''
    if duration > 4:
        page=page.replace('then predicts 2.1 seconds', f'then predicts {duration-1.9:.1f} seconds')
        start=page.index('<p><strong>Result:')
        end=page.index('</p>',start)+4
        page=page[:start]+f'<p>Three continuous {duration}-second comparisons, using the existing model and recorded inputs. No looping or resets within a clip. <a href="README.md">Recording details</a></p>'+page[end:]
        import re
        page=re.sub(r'<details><summary>Additional diagnostics and source metadata</summary>.*?</details>', '', page, flags=re.S)
    (root/'review.html').write_text(page)
    print(root/'review.html')

if __name__=='__main__':main()
