"""Build an offline review page from saved evidence; no model or GPU required."""
import json
from pathlib import Path


def main():
    root = Path(__file__).parent / "results/2026-09-17"
    payload = {
        "source": json.loads((root / "source/recorded_clip.json").read_text()),
        "protocol": json.loads((root / "live/protocol.json").read_text()),
    }
    html = r'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Melee — evidence review</title>
<style>
body{max-width:1000px;margin:32px auto;padding:0 24px;background:#151719;color:#eceeef;font:17px/1.55 system-ui}
h1{font-size:30px}h2{font-size:23px;margin-top:42px}p{max-width:850px}a{color:#8bd7d0}
video{display:block;width:min(100%,768px);background:black}video.pair{width:min(100%,500px)}
output{display:block;max-width:900px;min-height:76px;padding:14px;background:#23272b;white-space:pre-wrap;font:14px/1.6 ui-monospace,monospace;margin:12px 0}
.note{color:#bec7cf}.warning{border-left:3px solid #e3b65f;padding-left:15px}button{padding:8px 12px;margin:6px 8px 0 0;font:inherit;cursor:pointer}
details img{width:100%;cursor:zoom-in}summary{cursor:pointer}
</style>
<h1>Melee: inputs, predictions, and limits</h1>
<p><a href="matched/review.html"><b>New: matched original / codec / prediction comparisons</b></a></p>
<p>Review the saved experiment. All videos below are recordings. This page needs no GPU; these controls only play, pause, and seek the recordings.</p>
<p class="warning">Current finding: inputs change the predictions, but faithful movement has not been demonstrated. Codec reconstruction already blurs fighters. More decoder history made little visible difference.</p>

<h2>1. What was actually recorded?</h2>
<p>This is the original four-second source clip used for both intervention experiments. The readout follows the packaged controller and state records as you play or seek. It is not a prediction.</p>
<video id="source" controls preload="metadata" src="source/recorded_clip.mp4"></video>
<output id="source-readout">Loading source metadata…</output>
<button data-step="source" data-delta="-0.05">Back 0.05 s</button><button data-step="source" data-delta="0.05">Forward 0.05 s</button>
<p class="note">For this match, P1 is Captain Falcon and P2 is Fox. These are active-player slots, not left/right screen position; the original controller ports are 2 and 3. Reparsed source inputs match the packaged records in the selected clips from this match. Gross visual alignment is consistent; frame-perfect render alignment remains unproven. Raw inputs below are at 60 Hz; the model used OR pooling to 20 Hz.</p>

<h2>2. What changes when one input changes?</h2>
<p><b>Both halves are model output.</b> Top: recorded inputs. Bottom: the same inputs with the labeled intervention. Before 1.9 s, output reconstructs real context. From 1.9 s, it predicts new frames. At 2.0 s, the intervention starts.</p>
<p>Look for a recognizable fighter responding plausibly. A difference in pixels alone does not establish correct movement. After 4 s the source actions repeat; there is no matching uninterrupted real trajectory.</p>
<label for="experiment">Comparison </label><select id="experiment"><option value="jump_seed7">Hold P1 jump</option><option value="right_axis_seed7">Hold P1 right</option></select>
<video id="pair" class="pair" controls preload="metadata" src="jump_seed7/intervention.mp4"></video>
<output id="pair-readout"></output>
<button data-step="pair" data-delta="-0.1">Back 0.1 s</button><button data-step="pair" data-delta="0.1">Forward 0.1 s</button>
<p class="note">The intervention readout describes the controlled change, not a complete per-frame input log. The repeated baseline was identical and the two arms matched before intervention. These checks passed on one seed.</p>

<h2>3. Which inputs were sent in the longer session?</h2>
<p>This separate scripted test sends neutral, right, jump, left, then neutral. The readout shows the exact submitted keys from its request log. All displayed frames are generated; the real seed is not included. Export playback is 20 fps, not a measurement of live responsiveness.</p>
<video id="live" controls preload="metadata" src="live/scripted_30s.mp4"></video>
<output id="live-readout"></output>
<button data-step="live" data-delta="-0.1">Back 0.1 s</button><button data-step="live" data-delta="0.1">Forward 0.1 s</button>

<h2>4. Where does detail disappear?</h2>
<p>Each row is one moment. Columns: original source, full codec reconstruction, then decoding with 1, 4, and 8 latents of history. These are reconstruction comparisons, not future predictions. Click an image to inspect it at full resolution.</p>
<details><summary>Show all four fixed codec comparisons</summary>__SHEETS__</details>
<p><a href="README.md">Full results and limitations</a> · <a href="live/protocol.json">Scripted input log</a> · <a href="source/recorded_clip.json">Source inputs and state</a></p>
<script>
const data=__DATA__;
const videos=[...document.querySelectorAll('video')];
const source=document.getElementById('source'),pair=document.getElementById('pair'),live=document.getElementById('live');
const experiment=document.getElementById('experiment');
// These small local recordings fit in memory. Blob URLs enable seeking even
// when the review is served by Python's basic server without HTTP Range support.
const mediaCache=new Map();
async function loadRecording(video,path){
 if(!mediaCache.has(path))mediaCache.set(path,fetch(path).then(r=>{if(!r.ok)throw Error('Cannot load '+path);return r.blob()}).then(b=>URL.createObjectURL(b)));
 video.src=await mediaCache.get(path);video.load();
}
function keysText(keys){return keys.length?keys.join(' · '):'neutral (no keys)'}
// Browser seeks can land a microsecond before the requested frame boundary.
function frameAt(time,fps){return Math.floor(time*fps+1e-4)}
function render(){
 const sf=Math.min(data.source.actions.length-1,frameAt(source.currentTime,data.source.source_fps));
 const state=data.source.state[sf];
 document.getElementById('source-readout').textContent=`SOURCE ${source.currentTime.toFixed(2)} s · packaged frame ${sf}\nInputs: ${keysText(data.source.actions[sf].keys)}\n`+
 Object.entries(state).map(([p,s])=>`${p.toUpperCase()}: x ${s.x.toFixed(1)}, y ${s.y.toFixed(1)}, damage ${s.percent.toFixed(1)}%, stocks ${s.stocks}, airborne ${s.airborne}`).join('\n');
 const t=pair.currentTime,f=frameAt(t,20),phase=f<38?'Reconstructed real context':'GENERATED continuation';
 const change=experiment.value==='jump_seed7'?'P1_X (jump) forced ON; other inputs preserved':'P1 right forced ON, P1 left OFF; other inputs preserved';
 document.getElementById('pair-readout').textContent=`${t.toFixed(2)} s · ${phase}\nTOP: baseline controller sequence\nBOTTOM: ${f<40?'same inputs as top':change}${f>=80?'\nRecorded action sequence is now repeating.':''}`;
 const i=Math.min(data.protocol.rows.length-1,frameAt(live.currentTime,10)),row=data.protocol.rows[i];
 document.getElementById('live-readout').textContent=`GENERATED ${live.currentTime.toFixed(2)} s · request ${row.request}\nSubmitted inputs: ${keysText(row.keys)}\nRecorded server work: ${row.ms} ms for two frames (excludes network latency)`;
}
for(const v of videos){for(const event of ['timeupdate','seeked','loadedmetadata'])v.addEventListener(event,render);v.addEventListener('play',()=>videos.filter(x=>x!==v).forEach(x=>x.pause()))}
experiment.addEventListener('change',async()=>{experiment.disabled=true;pair.pause();try{await loadRecording(pair,experiment.value+'/intervention.mp4');render()}finally{experiment.disabled=false}});
for(const b of document.querySelectorAll('button[data-step]'))b.addEventListener('click',()=>{const v=document.getElementById(b.dataset.step);v.pause();const time=Math.round((v.currentTime+Number(b.dataset.delta))*1000)/1000;v.currentTime=Math.max(0,Math.min(v.duration||0,time));render()});
render();
for(const v of videos)loadRecording(v,v.getAttribute('src')).catch(e=>{document.getElementById(v.id==='pair'?'pair-readout':v.id==='live'?'live-readout':'source-readout').textContent=e.message});
</script></html>'''
    sheets = "".join(f'<p>Clip {i}</p><a href="context/clip_{i:02d}.png"><img alt="Codec comparison for clip {i}" src="context/clip_{i:02d}.png"></a>' for i in range(4))
    html = html.replace("__SHEETS__", sheets).replace("__DATA__", json.dumps(payload).replace("<", "\\u003c"))
    (root / "review.html").write_text(html)
    print(root / "review.html")


if __name__ == "__main__":
    main()
