"""One client, 30 seconds of generated game time; scripted inputs, not a human playtest."""
import asyncio, io, json, statistics, subprocess, time
from pathlib import Path
import websockets
from PIL import Image
OUT=Path('/workspace/results/live'); OUT.mkdir(exist_ok=True)
async def main():
    rows=[]; rec=None; start=time.perf_counter()
    try:
        async with websockets.connect('ws://127.0.0.1:8765',max_size=None) as ws:
            for i in range(300):
                keys=['P1_joy_x_pos'] if 20<=i<40 else ['P1_X'] if 40<=i<50 else ['P1_joy_x_neg'] if 60<=i<80 else []
                tick=time.perf_counter()
                await ws.send(json.dumps({'keys':keys}))
                data=await asyncio.wait_for(ws.recv(),timeout=30)
                h=int.from_bytes(data[:4],'big'); meta=json.loads(data[4:4+h]); a=int.from_bytes(data[4+h:8+h],'big'); o=8+h
                for raw in [data[o:o+a],data[o+a:]]:
                    im=Image.open(io.BytesIO(raw)).convert('RGB'); assert im.size==(384,288),im.size
                    if rec is None:
                        rec=subprocess.Popen(['ffmpeg','-y','-f','rawvideo','-pix_fmt','rgb24','-s','384x288','-r','20','-i','-','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(OUT/'scripted_30s.mp4')],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                    rec.stdin.write(im.tobytes())
                assert meta['step']==i+1,meta
                rows.append(dict(request=i,keys=keys,round_trip_ms=round((time.perf_counter()-tick)*1000,2),**meta))
            await ws.send(json.dumps({'reset':1}))
            await ws.send(json.dumps({'keys':[]}))
            data=await asyncio.wait_for(ws.recv(),timeout=30); h=int.from_bytes(data[:4],'big'); reset=json.loads(data[4:4+h])
            assert reset['dream_s']==0.1,reset
        result=dict(kind='scripted localhost protocol check; not browser or human playtest',generated_seconds=30,frames=600,steps=300,wall_seconds=round(time.perf_counter()-start,2),server_ms_mean=statistics.mean(x['ms'] for x in rows),server_ms_median=statistics.median(x['ms'] for x in rows),server_ms_p95=sorted(x['ms'] for x in rows)[284],reset_response=reset,rows=rows)
        (OUT/'protocol.json').write_text(json.dumps(result,indent=2))
        print(json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)
    finally:
        if rec:
            rec.stdin.close(); rec.wait()
            assert rec.returncode==0,rec.returncode
asyncio.run(main())
