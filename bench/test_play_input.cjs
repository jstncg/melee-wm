const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync(require('node:path').join(__dirname,'play.html'),'utf8');
const js=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(x=>x[1]).join('\n');
function page(){
 const nodes={},events={},sent=[];let socket;
 const get=id=>nodes[id]||(nodes[id]={textContent:'',focus(){},getContext(){return {}},replaceChildren(){},append(){}});
 class WS{constructor(){socket=this;this.readyState=1}send(x){sent.push(JSON.parse(x))}}WS.OPEN=1;
 const ctx=vm.createContext({document:{getElementById:get},addEventListener:(k,f)=>events[k]=f,WebSocket:WS,URLSearchParams,location:{search:''},performance:{now:()=>1000},setInterval(){},Set,console});
 vm.runInContext(js,ctx);socket.onopen();get('toggle').onclick();
 const key=(kind,code)=>events[kind]({code,key:code,preventDefault(){}});
 return {nodes,sent,ctx,key};
}
{
 const p=page();p.key('keydown','KeyA');p.key('keyup','KeyA');vm.runInContext('pump()',p.ctx);
 assert.deepEqual(p.sent.at(-1).keys,['P2_joy_x_neg'],'a tap between polling ticks must reach the model');
}
{
 const p=page();p.key('keydown','ArrowLeft');p.nodes.toggle.onclick();p.nodes.toggle.onclick();vm.runInContext('pump()',p.ctx);
 assert.deepEqual(p.sent.at(-1).keys,[],'pausing must clear held and pending input');
}
console.log('Input checks passed');
