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
for(let j=0;j<ITEMS.length;j++){
 load(j);
 assert.equal(selected.tracks.length,3);
 assert.equal(now,selected.at);
 assert.equal(Boolean(selected.human),Boolean(DATA.cuts[j].cmu));
 assert.equal($('actor').hidden,!selected.human);
 assert.equal($('seek').max,schedule.length-1);
 for(let idx=0;idx<schedule.length;idx++)assert.equal(schedule[idx],idx*20000);
 for(let k=0;k<selected.tracks.length;k++){
   const tr=selected.tracks[k];
   assert.equal(tr.mech.length,tr.time.length*5);
   assert.equal(tr.data.length,tr.time.length*tr.stride);
   assert.equal(tr.p.length,tr.time.length*M.nbody*7);
   assert.equal(tr.xyz.length,tr.time.length*3);
   assert.equal(tr.dz.length,tr.time.length*4);
   assert.equal(tr.rms.length,tr.time.length);
   assert.equal(tr.norm.length,tr.time.length);
   for(const a of [tr.xyz,tr.dz,tr.rms,tr.norm])assert.ok(a.every(Number.isFinite));
   assert.equal(tr.lat.length,tr.time.length);
   assert.equal(tr.soles.length,tr.time.length*16);
   assert.ok(tr.lat.every(Number.isFinite)&&tr.soles.every(Number.isFinite));
   assert.ok(Math.max(...tr.lat.map(Math.abs))<=selected.radius+1e-4);
   if(tr.plan){
     assert.equal(tr.plan.length,tr.time.length*4);
     assert.ok(tr.plan.every(Number.isFinite));
     for(let t=0;t<tr.time.length;t++)assert.ok([-1,0,1].includes(tr.plan[t*4+2]));
   }
   if(selected.height)assert.equal(selected.tracks.at(-1).family,'height');
   if(tr.family==='height'){
     assert.equal(tr.elevation.length,(tr.time.length-1)*64);
     assert.ok(tr.elevation.every(Number.isFinite));
   }
   const maximum=Math.max(...tr.norm);
   assert.ok(maximum<=selected.scale+1e-5);
   assert.ok(Math.abs(tr.norm[tr.peak]-maximum)<1e-4);
 }
 if(selected.human)assert.equal(selected.human.xyz.length,(selected.human.last-selected.human.first+1)*51);
 for(const view of ['side','front','plan','orbit','feet','upper','map']){
   setView(view);
   if(view==='upper')$('ghost').onclick();
   for(const k of [0,Math.floor(schedule.length/2),schedule.length-1])gotoFrame(k);
 }
 gotoFrame(0);$('step').onclick();assert.equal(now,1);$('prev').onclick();assert.equal(now,0);
 $('momJump').onclick();assert.equal(now,selected.tracks[2].peak);assert.equal(showTransfer,false);
 $('curveType').onclick();assert.equal(showTransfer,true);
 for(const k of selected.impact){gotoFrame(k-1);$('hitJump').onclick();assert.equal(now,k)}
 for(const k of selected.peaks){gotoFrame(k-1);$('planJump').onclick();assert.equal(now,k)}
 for(const k of selected.preCues){if(k>0){gotoFrame(k-1);$('cueJump').onclick();assert.equal(now,k)}}
 gotoFrame(0);
 if(selected.forces.length){
   $('pushJump').onclick();assert.equal(now,selected.forces[0]);
   if(!($('stepJump').disabled)){
     gotoFrame(0);$('stepJump').onclick();assert.equal(now,selected.tracks[2].after[0][0]);
   }
 }
 for(const e of $('phase').children)e.onclick();
 for(const k of selected.stops){gotoFrame(k-1);$('stopJump').onclick();assert.equal(now,k)}
}
console.log('Validated',DATA.cases.length,'three-way episodes, clocks, fallback scenes, CoM, planning, momentum and clearance values, cue and impact controls.');
`;
vm.runInNewContext(script+'\n'+check,sandbox,{timeout:45000});
const folder=path.dirname(path.join(__dirname, process.argv.includes('--preview')?'preview':'','replay.html'));
if(fs.existsSync(path.join(folder,'index.html'))){
 const page=fs.readFileSync(path.join(folder,'index.html'),'utf8');
 const body=page.match(/<script>([\s\S]+?)<\/script>/)[1];
 const manifest=JSON.parse(fs.readFileSync(path.join(folder,'video.json'),'utf8'));
 const elements=new Map([...page.matchAll(/ id="([^"]+)"/g)].map(m=>[m[1],node()]));
 const film=elements.get('film');
 film.addEventListener=noop;film.play=async()=>{};film.pause=noop;
 elements.get('detail').addEventListener=noop;
 const doc={...document,getElementById:k=>elements.get(k)};
 const manual=String.raw`
 assert.equal(n,manifest.native_chapters);
 assert.equal(n,manifest.chapters.length);
 for(let j=0;j<n;j++){
    items[j].onclick();
    const c=manifest.chapters[j];
    assert.equal(current,j);assert.equal($('title').textContent,c.title);
    for(let q of [0,Math.floor(c.ticks.length*.52),c.ticks.length-1]){
        video.currentTime=c.from_s+q/25+.01;update();
        assert.equal(current,j);
        const u=new URL($('detail').href,'https://local.invalid/');
        assert.equal(Number(u.searchParams.get('tick')),c.ticks[q]);
        assert.equal(Number(u.searchParams.get('seed')),c.seed);assert.equal(Number(u.searchParams.get('chapter')),j+1);
    }
 }
 $('next').onclick();assert.equal(current,0);
 $('prev').onclick();assert.equal(current,n-1);`;
 vm.runInNewContext(body+'\n'+manual,{document:doc,assert,manifest,URL},{timeout:15000});
 const j=Math.floor(manifest.chapters.length*.5),focus=manifest.chapters[j];
 const tick=focus.ticks[Math.floor(focus.ticks.length*.5)];
 const location={search:'?chapter='+(j+1)+'&seed='+focus.seed+'&view='+focus.view+'&tick='+tick};
 vm.runInNewContext(script+'\nassert.equal(now,tick);assert.equal(selected.seed,focus.seed);assert.equal(selected.note,focus.notes);assert.equal(Boolean(selected.human),Boolean(focus.human));',
  {...sandbox,tick,focus,location,URLSearchParams},{timeout:20000});
 console.log('Checked',manifest.native_chapters,'native MP4 chapter links, seek times and synchronized 3-D deep link.');
}
