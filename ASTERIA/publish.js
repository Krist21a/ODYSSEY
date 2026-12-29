// Offline atlas publisher. No dependencies or server required.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
process.chdir(__dirname);
const read=p=>fs.readFileSync(p,'utf8');
const get=p=>JSON.parse(read('maps/'+p+'.json'));
const DATA=get('deck'), STATION=get('station'), ISO=get('iso');
const js=read('source/atlas.js');
const html=read('source/atlas.html').replace('__PLAN__',JSON.stringify(DATA)).replace('__STATION__',JSON.stringify(STATION)).replace('__ISO__',JSON.stringify(ISO)).replace('__JS__',()=>js);
const els={};
const listeners={};
const doc={
  getElementById:k=>els[k]??={innerHTML:''},body:{},querySelectorAll:()=>[],
  addEventListener:(k,f)=>listeners[k]=f
};
const cx=vm.createContext({DATA,STATION,ISO,document:doc,location:{hash:'#deck'},window:{addEventListener(){},scrollTo(){}}});
vm.runInContext(js,cx);
const run=s=>vm.runInContext(s,cx);
const hit=obj=>listeners.click({target:{closest:()=>obj}});
assert.equal(run('route().length'),341);
const style='<style>text{font-family:"Microsoft YaHei UI","Microsoft YaHei",sans-serif} .en{font-family:Consolas,monospace}</style>';
const img=els.canvas.innerHTML.replace('<svg ','<svg width="3232" height="2496" ').replace('<defs>',style+'<defs>');
hit({dataset:{mode:'store'}});assert.equal(run('route().length'),105);
hit({dataset:{mode:'custom'}});assert.equal(run('route().length'),165);
hit({dataset:{gate:'1'}});assert.equal(run('route().length'),45);
hit({dataset:{gate:'1'}});assert.equal(run('route().length'),165);
hit({dataset:{key:'R'}});assert.equal(run('selected'),'R');
hit({id:'reset',dataset:{}});assert.equal(run('selected'),'W');
for(const k of ['station','iso','wake','overlook','deck']){
  cx.location.hash='#'+k;run('switchTab()');
  assert(!/NaN|undefined/.test(els.canvas.innerHTML));
  if(k==='overlook'){
    for(let j=0;j<5;j++){
      hit({dataset:{frame:String(j)}});
      const src=run('views[shot][0]');
      assert(els.canvas.innerHTML.includes('media/'+src+'.png')&&fs.existsSync('media/'+src+'.png'));
    }
    listeners.keydown({key:'ArrowRight',preventDefault(){}});assert.equal(run('shot'),0);
  }
}
for (const a of Object.keys(DATA.rooms))for(const b of Object.keys(DATA.rooms)){
  for(const on of [true,false]){
    let path=run("shortest('"+a+"','"+b+"',"+on+")");
    assert(path[0]===a&&path.at(-1)===b);
    if(!on)assert(!/CF|FC/.test(path));
  }
}
fs.writeFileSync('index.html',html);
fs.writeFileSync('TwelveYears.html',html.replace("includes(id)?id:'deck'","includes(id)?id:'overlook'"));
fs.writeFileSync('maps/Deck.svg',img);
console.log('5 views, 128 OD combinations, route presets, gate state, selection, reset OK.');
