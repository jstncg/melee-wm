const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync(require('node:path').join(__dirname,'play.html'),'utf8');
const js=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(x=>x[1]).join('\n');
function harness(){
 let now=0,socket;const nodes={},drawn=[];
 const get=id=>nodes[id]||(nodes[id]={textContent:'',focus(){},getContext(){return {drawImage(b){drawn.push(b.id)}}},replaceChildren(){},append(){}});
 class WS{constructor(){socket=this;this.readyState=1}send(){}}WS.OPEN=1;
 const c=vm.createContext({document:{getElementById:get},addEventListener(){},WebSocket:WS,URLSearchParams,location:{search:''},performance:{now:()=>now},setInterval(){},Set,console,DataView,Uint8Array,TextDecoder,Blob,createImageBitmap:async b=>({id:new Uint8Array(await b.arrayBuffer())[0],close(){}})});
 vm.runInContext(js,c);socket.onopen();get('toggle').onclick();
 return {drawn,async receive(a,b,t){now=t;const h=new TextEncoder().encode(JSON.stringify({input_t:t,step:a/2}));const buf=new ArrayBuffer(8+h.length+2),v=new DataView(buf);v.setUint32(0,h.length);new Uint8Array(buf,4,h.length).set(h);v.setUint32(4+h.length,1);new Uint8Array(buf,8+h.length,2).set([a,b]);socket.onmessage({data:buf});await vm.runInContext('decodeChain',c)},render(t){now=t;vm.runInContext('render()',c)}};
}
(async()=>{
 const p=harness();await p.receive(0,1,10);p.render(50);await p.receive(2,3,95);p.render(100);p.render(150);p.render(200);
 assert.deepEqual(p.drawn,[0,1,2,3],'a packet arriving 5ms early should not drop the preceding pending frame');
 const q=harness();for(let i=0;i<10;i+=2)await q.receive(i,i+1,i);for(let i=0;i<12;i++)q.render(50+i*50);
 assert.ok(q.drawn.length<=3,'a burst must not create an unbounded display backlog');assert.equal(q.drawn.at(-1),9,'display must catch up to the newest frame');
 console.log('Frame pacing checks passed');
})().catch(e=>{console.error(e);process.exitCode=1});
