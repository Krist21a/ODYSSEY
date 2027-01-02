// Offline unit checks for the embedded viewer, including the no-WebGL fallback.
// This tests synchronization and controls, not browser rendering or the GPU driver.
const fs=require('node:fs'), vm=require('node:vm'), path=require('node:path'), assert=require('node:assert/strict');
const html=fs.readFileSync(path.join(__dirname, process.argv.includes('--preview')?'preview':'','replay.html'),'utf8');
const script=html.match(/<script>([\s\S]+?)<\/script>/)[1];
const noop=()=>{};
const canvas2d=new Proxy({}, {get(t,k){
  if(k==='createRadialGradient')return ()=>({addColorStop:noop});
  return (...args)=>{for(const a of args)if(typeof a==='number')assert.ok(Number.isFinite(a),k+' received nonfinite coordinate')}
}});
function node(tag='div'){
  const children=[],cache=new Map();
  const count={canvas:3,'.value':8,'.foot':2,output:2,'.track':2};
  return {tagName:tag.toUpperCase(),children,style:{setProperty:noop},classList:{toggle:noop,remove:noop},
    clientWidth:355,clientHeight:340,dataset:{},setAttribute:noop,
    getContext:k=>k==='2d'?canvas2d:null,
    set innerHTML(v){children.length=0},get lastChild(){return children.at(-1)},
    appendChild(a){children.push(a)},append(...args){children.push(...args)},replaceChildren(...args){children.splice(0,children.length,...args)},
    querySelectorAll(k){if(!cache.has(k))cache.set(k,Array.from({length:count[k]??1},()=>node(k)));return cache.get(k)},
    querySelector(k){return this.querySelectorAll(k)[0]}
  }
}
const ids=new Map([...html.matchAll(/ id="([^"]+)"/g)].map(m=>[m[1],node()]));
const document={createElement:node,createDocumentFragment:node,createTextNode:s=>({textContent:s}),
                getElementById:k=>ids.get(k),querySelectorAll:()=>[],addEventListener:noop};
const sandbox={document,window:{addEventListener:noop},performance,cancelAnimationFrame:noop,requestAnimationFrame:noop,
               atob,console,assert};
const check=String.raw`
for(let j=0;j<DATA.cases.length;j++){
 load(j);
 assert.equal(selected.tracks.length,3);
 assert.equal($('actor').hidden,!selected.human);
 assert.equal($('seek').max,schedule.length-1);
 for(let idx=0;idx<schedule.length;idx++)assert.equal(schedule[idx],idx*20000);
 for(let k=0;k<selected.tracks.length;k++){
   const tr=selected.tracks[k];
   assert.equal(tr.mech.length,tr.time.length*5);
   assert.equal(tr.data.length,tr.time.length*tr.stride);
   assert.equal(tr.p.length,tr.time.length*M.nbody*7);
 }
 if(selected.human)assert.equal(selected.human.xyz.length,(selected.human.last-selected.human.first+1)*51);
 for(const view of ['side','front','plan','orbit','feet','upper','map']){
   setView(view);
   if(view==='upper')$('ghost').onclick();
   for(const k of [0,Math.floor(schedule.length/2),schedule.length-1])gotoFrame(k);
 }
 gotoFrame(0);$('step').onclick();assert.equal(now,1);$('prev').onclick();assert.equal(now,0);
 if(selected.forces.length){
   $('pushJump').onclick();assert.equal(now,selected.forces[0]);
   if(!($('stepJump').disabled)){
     gotoFrame(0);$('stepJump').onclick();assert.equal(now,selected.tracks[2].after[0][0]);
   }
 }
 for(const e of $('phase').children)e.onclick();
 for(const k of selected.stops){gotoFrame(k-1);$('stopJump').onclick();assert.equal(now,k)}
}
console.log('Validated',DATA.cases.length,'three-way episodes, clocks, fallback scenes, motion and impact controls.');
`;
vm.runInNewContext(script+'\n'+check,sandbox,{timeout:45000});
