const $=id=>document.getElementById(id), entries=Object.entries, rooms=DATA.rooms, pts=DATA.points;
const ice='#93e6f0',amber='#ffb563',pale='#e7f0f6',muted='#8fa7b6',mint='#87e8b8',red='#ff816f';
let mode='mission',start='C',goal='F',gate=false,selected='W',tab='',tags=true;
const points=p=>p.map(([x,y])=>x+','+(-y)).join(' ');
const line=(ps,c,w=.2,add='')=>`<polyline points="${ps.join(' ')}" fill="none" stroke="${c}" stroke-width="${w}" ${add}/>`;
const label=(x,y,s,f=2.5,c=pale,anchor='start',add='')=>`<text x="${x}" y="${y}" fill="${c}" font-size="${f}" text-anchor="${anchor}" ${add}>${s}</text>`;
const mono=(x,y,s,f=2.2,c=muted,a='start',extra='')=>label(x,y,s,f,c,a,`class="en" ${extra}`);
const circle=(x,y,r,fill='none',col='none',width=.2,add='')=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}" stroke="${col}" stroke-width="${width}" ${add}/>`;
const rect=(x,y,w,h,c,add='')=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${c}" ${add}/>`;
const svg=(v,s,name)=>`<svg id="sheet" xmlns="http://www.w3.org/2000/svg" viewBox="${v}" role="group" aria-label="${name}">${s}</svg>`;
const jump=k=>`data-key="${k}" tabindex="0" role="button" aria-label="${rooms[k]?.name||'查看首区'}"`;
const spot=(p)=>[p[0],-p[1]];
const dist=(a,b)=>Math.hypot(pts[a][0]-pts[b][0],pts[a][1]-pts[b][1]);
function shortest(a,b,on){
  const queue=[[0,a]],seen=new Set();
  while(queue.length){
    queue.sort((a,b)=>a[0]-b[0]);
    let [len,seq]=queue.shift(),k=seq.slice(-1);
    if(k===b)return seq;
    if(seen.has(k))continue;
    seen.add(k);
    for(const e of DATA.edges){
      if((e==='CF'&&!on)||!e.includes(k))continue;
      let j=e.replace(k,'');
      if(!seen.has(j))queue.push([len+dist(k,j),seq+j]);
    }
  }
  throw Error('请检查地图连通性');
}
function route(){
  let seq=mode==='mission'?DATA.mission:mode==='store'?'WSF':shortest(start,goal,gate);
  let length=0;
  for(let i=1;i<seq.length;i++)length+=dist(seq[i-1],seq[i]);
  return {seq,length,visible:[...seq].filter(k=>rooms[k])};
}
function deck(){
  let {seq}=route(), u=seq[0],v=seq.at(-1);
  let s=`<defs>
  <pattern id="grid" width="10" height="10" patternUnits="userSpaceOnUse">
  <path d="M10 0H0V10" stroke="#293d4d" fill="none" stroke-width=".135"/><path d="M.66 0H0V.66M9.33 0H10V.66M0 9.33V10H.66M9.33 10H10V9.33" stroke="#435866" stroke-width=".18" fill="none"/></pattern>
  <pattern id="plate" width="2.5" height="2.5" patternUnits="userSpaceOnUse"><path d="M2.5 0H0V2.5" stroke="#7fa2b6" opacity=".25" fill="none" stroke-width=".146"/></pattern>
  <pattern id="stripe" width="1.2" height="1.2" patternUnits="userSpaceOnUse" patternTransform="rotate(40)"><path d="M0 0V1.2" stroke="#adc2c8" stroke-width=".35"/></pattern>
  <radialGradient id="sea"><stop stop-color="#142631"/><stop offset="1" stop-color="#080f16"/></radialGradient>
  <filter id="light" x="-100%" y="-100%" width="300%" height="300%"><feGaussianBlur stdDeviation=".87"/></filter>
  </defs>`;
  s+=rect(-104,-80,208,160,'url(#sea)')+rect(-104,-80,208,160,'url(#grid)');
  for(const x of [-94,94])for(const y of [-73,73]){
    s+=line([[x-Math.sign(x)*3,y],[x,y],[x,y-Math.sign(y)*3]],'#7693a3',.21);
  }
  s+=mono(-89,-64,'RING  01    /    HABITAT',2.15,ice,'start','letter-spacing=".36"');
  s+=label(-89.4,-54.5,'苏醒区',7,pale,'start','font-weight="600" letter-spacing=".75"');
  s+=mono(-89,-49.2,'158 × 129 m    /    '+DATA.area.toLocaleString('en-US')+' m²',2.25,muted);
  s+=line([[-89,-41.6],[-82,-41.6]],amber,.62)+label(-80,-40.73,'当前路线',2.34,'#bbccda');
  s+=line([[-89,-36],[-82,-36]],'#95b3c3',.39,'stroke-dasharray="1 .65"')+label(-80,-35.13,'可选通道',2.34,'#bbccda');
  s+=rect(-88.9,-31.2,6.87,1.24,'url(#stripe)')+label(-80,-29.78,'固定设备',2.34,'#bbccda');
  // The arrow indicates the actual station axes, not geographic north.
  s+=`<g transform="translate(82 -56)">${circle(0,0,6,'none','#456575',.2)}<path d="M0 -7.5L1.9 2 0 .5 -1.9 2Z" fill="${ice}"/>`+
    line([[0,4.6],[0,0],[7.5,0]],'#6c8998',.21)+mono(0,-9,'+Y',2.2,pale,'middle')+mono(9,.6,'+X',2.12,pale)+label(0,10,'环向',2.25,muted,'middle')+`</g>`;
  // Scale reference is in metres along either local axis.
  
  for(let j=0;j<4;j++)s+=rect(69+j*5,69,5,.79,j%2===0?pale:'#45606f');
  s+=mono(69,67.8,'0',2,muted)+mono(79,67.8,'10',2,muted,'middle')+mono(89,67.8,'20 m',2,muted,'end');
  s+=mono(-89,70,'G1   /   ORIGIN   −60, 0',1.91,muted);
  for(const c of DATA.cells){
    const isService='SRF'.includes(c.k),hot=c.k===selected;
    const base=hot?'#284d58':isService?'#28323b':c.k.length===2?'#172934':'#203949';
    s+=`<polygon points="${points(c.poly)}" fill="${base}" stroke="${base}" stroke-width=".08"/>`;
    s+=`<polygon points="${points(c.poly)}" fill="url(#plate)"/>`;
  }
  for(const {a,b,k} of DATA.walls){
    const p=[spot(a),spot(b)],c=selected===k?ice:'SRF'.includes(k)?'#ad987f':'#7faabc';
    s+=line(p,'#0b151e',1.39,'stroke-linecap="round"')+line(p,c,selected===k?.664:.411,'stroke-linecap="square"');
    let [x,y]=p[0],[j,h]=p[1],n=Math.floor(Math.hypot(x-j,y-h)/4);
    for(let i=0;i<n;i++)s+=rect(x+(j-x)*(i+.5)/n-.26,y+(h-y)*(i+.5)/n-.26,.52,.52,c);
  }
  for(const r of [2.9,5.6,6.3,8.15,13.4])s+=circle(0,0,r,'none','#5a8399',r===5.6?.39:.147);
  for(let j=0;j<48;j++){
    let a=j*Math.PI/24;
    s+=line([[6.68*Math.cos(a),6.68*Math.sin(a)],[(j%6?7.1:7.84)*Math.cos(a),(j%6?7.1:7.84)*Math.sin(a)]],'#688fa0',.155);
  }
  for(const p of DATA.props){
    let {x,y,w,d,t,k}=p;y*=-1;
    let warm='SFR'.includes(k),color=warm?'#b29a7a':'#84abbd';
    let b=x-w/2,a=y-d/2;
    if(['arm','pier'].includes(t)){
      s+=circle(x,y,w/2,'#152330',color,.25)+circle(x,y,w*.29,color);continue;
    }
    s+=rect(b,a,w,d,'#101e29',`stroke="${color}" stroke-width=".154"`);
    s+=rect(b+.28,a+.28,w-.56,d-.56,color,'opacity=".33"');
    if(['crate','bay','rack','train'].includes(t)){
      s+=rect(b+.44,a+.5,w-.88,d-1,'url(#stripe)','opacity=".55"');
      if(t==='train')for(let i=0;i<5;i++)s+=rect(b+.12,a+4*i+3,w-.24,.69,'#121e2a');
    }
  }
  s+=rect(-24,53.26,48,1.09,'#ae8a60','opacity=".57"')+rect(-2.54,52.1,5.08,3.42,'#b48752')+line([[-24,-64.3],[24,-64.3]],ice,.357);
  for(const edge of DATA.edges){
    if(edge==='CF'&&!gate)continue;
    s+=line([...edge].map(i=>spot(pts[i])),'#94adbd',.354,'stroke-dasharray="1.04 .87"');
  }
  let g=gate?mint:red;
  s+=rect(-5,21.42,10,2.16,g,'opacity=".12"');
  if(!gate)s+=line([[-5,22.5],[5,22.5]],red,.82)+circle(0,22.5,1.63,'#301d23',red,.3)+line([[-.68,21.82],[.68,23.18]],red,.31)+line([[.68,21.82],[-.68,23.18]],red,.31);
  else for(const q of [-1,1])s+=rect(q*4.41-.62,22.03,1.24,.94,mint);
  s+=`<g data-gate="1" tabindex="0" role="button" style="cursor:pointer" aria-label="切换南闸">`+line([[5,22.5],[8,22.5]],g,.17)+rect(8,19.923,17.37,5.21,gate?'#11322f':'#321f26',`stroke="${g}" stroke-width=".135" rx=".55"`)+label(16.68,23.38,gate?'南闸 · 已开':'南闸 · 断电',2.415,g,'middle')+`</g>`;
  let trail=[...seq].map(k=>spot(pts[k]));
  if(trail.length>1){
    s+=line(trail,amber,1.33,'filter="url(#light)" opacity=".43"')+line(trail,'#161e26',1.131)+line(trail,amber,.61);
    for(let j=1;j<trail.length;j++){
      let [a,b]=trail[j-1],[x,y]=trail[j],ang=Math.atan2(y-b,x-a)*180/Math.PI;
      for(const f of (Math.hypot(x-a,y-b)>50?[.34,.72]:[.5])){
        if(gate&&x===a&&x===0&&(b+y)===45)continue;
        s+=`<path transform="translate(${a+(x-a)*f},${b+(y-b)*f}) rotate(${ang})" d="M-1.28 -1.08 L1.22 0 -1.28 1.08" stroke="${amber}" fill="#273241" stroke-width=".45"/>`;
      }
    }
  }
  let L={W:[-61,-19.37,-61,-13],C:[-28,-14,-14,-9],O:[-26.4,-36,-9,-35],V:[0,-71.1,0,-65],T:[42,-20.6,51,-16],R:[50,65.4,54,59],F:[0,70.47,0,64],S:[-58,63.17,-58,57]};
  for(const [k,r] of entries(rooms)){
    let [x,y]=spot(pts[k]),[tx,ty,ax,ay]=L[k],sel=k===selected,c=sel?ice:seq.includes(k)?amber:'#9abbcb';
    let wid=r.name.length*3.07+8.01,b=tx-wid/2;
    s+=`<g ${jump(k)}><polygon fill="transparent" points="${points(DATA.cells.find(q=>q.k===k).poly)}"/>`;
    if(k===u||k===v){
      s+=circle(x,y,2.81,'#392e24',amber,.24)+circle(x,y,1.738,amber);
      if(k===v)s+=rect(x-.817,y-.817,1.634,1.634,'#402913');
      else s+=`<path d="M${x-.667} ${y-1.02} l1.77 1.02 -1.77 1.02Z" fill="#5c3316"/>`;
    }else s+=circle(x,y,1.04,'#162837',c,.345)+circle(x,y,.367,c);
    if(k==='W')s+=mono(-73,-2.24,'G1',2.446,ice,'start','font-weight="bold"');
    s+=line([[ax,ay],[tx,ty]],'#627f90',.18)+circle(ax,ay,.346,c);
    s+=rect(b,ty-2.98,wid,5.96,sel?'#14313e':'#0b151f',`class="pin" stroke="${sel?ice:'#375262'}" stroke-width=".176" rx=".68"`);
    s+=mono(b+1.035,ty+.875,r.n,2.53,c,'start','font-weight="bold"')+label(b+5.88,ty+1.04,r.name,3.03,sel?ice:pale,'start','class="cn" font-weight="600"');
    s+='</g>';
  }
  return svg('-101 -78 202 156',s,'首区可交互路线图');
}
function picture(file,w,h){
  return `<image href="media/${file}.png" x="0" y="0" width="${w}" height="${h}"/>`;
}
function station(){
  let s=picture('Station',1600,900);
  s+=`<defs><linearGradient id="fade" x2="0%" y2="100%"><stop stop-color="#031019" stop-opacity="0"/><stop offset="1" stop-color="#020910" stop-opacity=".93"/></linearGradient></defs>`;
  s+=rect(0,607,1600,293,'url(#fade)');
  s+=mono(62,65,'ORBITAL   ATLAS      /      01',15,ice,'start','letter-spacing="2"');
  s+=label(58,132,'三环之城',52,pale,'start','font-weight="600" letter-spacing="8"');
  s+=label(62,172,'地球轨道上的无人栖息地',18,'#b2c4ce','start','letter-spacing="2.4"');
  const names={
    A:[691,738,'苏醒区','首区入口   /   查看平面图  →'],
    B:[319,243,'居住环','倒悬之城 · 无人交通站'],
    C:[683,91,'生态环','失控的生态穹顶'],
    D:[1295,145,'工业环','黑暗能源核心'],
    E:[1334,358,'失重中央轴','对接港 · 轴向转运'],
    F:[1308,619,'外壁','世界尽头 · 舱外检修道']
  };
  if(tags)for(const [k,[a,b,t,sub]] of entries(names)){
    const x=STATION[k][0]*1600,y=STATION[k][1]*900,ac=k==='A',color=ac?amber:ice,w=ac?276:241;
    let q=a>x?a:a+w;
    let path=k==='B'?[[x,y],[x-35,b+32],[a+112,b+32]]:k==='C'?[[x,y],[a+56,b+34]]:k==='D'?[[x,y],[x+66,b],[a,b]]:[[x,y],[q+(q<x?24:-34),b],[q,b]];
    let block=line(path,'#07121a',3.6)+line(path,color,1.22);
    block+=circle(x,y,ac?11.5:7.61,'#081720',color,1.64)+circle(x,y,ac?5.7:3.55,color);
    block+=rect(a,b-34,w,73,'#06121bee',`rx="4" stroke="${ac?'#d48e4e':'#365260'}" class="pin"`);
    block+=rect(a,b-33,3,71,color)+label(a+17,b-3,t,22.2,ac?amber:pale,'start','font-weight="600" letter-spacing="2"');
    block+=label(a+17,b+24,sub,15.9,ac?'#f5cfac':'#abc1d0','start','letter-spacing="1"');
    s+=ac?`<g ${jump('A')}>${block}</g>`:block;
  }
  s+=label(63,792,'人类失联十二年后，地球发来一条新的维护指令。',20,pale,'start','font-weight="500" letter-spacing="1.2"');
  s+=label(63,829,'接收者只有一台刚从休眠中醒来的 Unitree G1。',17,'#abc7d8','start','letter-spacing="1"');
  let stats=[['8.0','km','轴向全长'],['3.0','km','环城参考直径'],['120,000','','设计人口'],['0','','在站人类']];
  stats.forEach(([n,unit,t],j)=>{
    let x=[866,1031,1236,1466][j];
    s+=line([[x-25,787],[x-25,856]],'#334958',1)+mono(x,822,n,35.5,j===3?amber:pale)+mono(x+72,822,unit,19,muted)+label(x,853,t,16.2,'#9eb6c3','start','letter-spacing="1.6"');
  });
  return svg('0 0 1600 900',s,'ASTERIA 空间站轨道总图');
}
function cutaway(){
  let s=picture('Sector',1500,1010);
  const dest={W:[218,214],C:[518,416],O:[620,286],V:[1050,92],S:[206,831],F:[538,919],R:[1206,885],T:[1285,447]};
  if(tags){
    s+=mono(45,65,'RING 01    /    CUTAWAY',17,ice,'start','letter-spacing="2.2"')+
       label(42,125,'首区剖视',43,pale,'start','font-weight="600" letter-spacing="5"');
    for(const [k,r] of entries(rooms)){
      let x=ISO[k][0]*1500,y=ISO[k][1]*1010,[a,b]=dest[k],sel=selected===k,c=sel?amber:ice,w=74+r.name.length*22;
      s+=`<g ${jump(k)}>`+line([[x,y],[a,b]],'#07121b',4)+line([[x,y],[a,b]],c,1.4)+circle(x,y,9,'#0b1a22',c,2)+circle(x,y,4,c);
      s+=rect(a-w/2,b-23,w,46,'#0a151ff5',`stroke="${sel?amber:'#587781'}" class="pin" rx="5"`);
      s+=mono(a-w/2+13,b+7,r.n,20,c)+label(a-w/2+47,b+8,r.name,21.4,sel?amber:pale,'start','font-weight="600"')+'</g>';
    }
  }
  return svg('0 0 1500 1010',s,'居住环首区三维剖视图');
}
let shot=0;
const views=[
  ['Solitude','末班车','列车停在断口前。十二年过去了，三节车厢还在那里。','BLENDER  /  24 mm'],
  ['Scarf','空座','水渍漫到了椅脚，一条褪色的围巾还搭在靠背上。','BLENDER  /  32 mm'],
  ['Gravity','悬城','从这里仰望，头顶的街区和对岸的塔楼几乎连在一起。','BLENDER  /  19.5 mm'],
  ['TwelveYears_Study','气氛设定图','设计参考，画面由图像模型生成。其余镜头来自可编辑的 Blender 工程。','CONCEPT ART  /  AI'],
  ['Overlook','初版对照','初版观景台保留了较低的窗梁、连续的光轨和通电状态的住宅。','BLENDER  /  V1']
];
function overlook(){
  const v=views[shot],t=views.map((a,i)=>'<button data-frame="'+i+'" aria-pressed="'+(i===shot)+'"><small>0'+(i+1)+'</small>'+a[1]+'</button>').join('');
  return '<div id="cinema"><div class="viewbar"><strong>倒悬之城 <span>／ 第十二年</span></strong><div class="shotrow">'+t+
    '</div></div><a class="negative" href="media/'+v[0]+'.png" target="_blank" title="打开原图">'+
    '<img src="media/'+v[0]+'.png" alt="'+v[1]+'。'+v[2]+'"></a>'+
    '<div class="subtitle"><div><b>'+v[1]+'</b><span>'+v[2]+'</span></div><small>'+v[3]+'</small></div></div>';
}
function wake(){
  let s=picture('Receiver',1600,800);
  if(tags){
    s+=`<defs><linearGradient id="fog"><stop stop-color="#040b10" stop-opacity="0"/><stop offset="1" stop-color="#03090f" stop-opacity=".98"/></linearGradient></defs>`+
      rect(786,0,815,800,'url(#fog)');
    s+=mono(1112,264,'HABITAT    /    01',17,ice,'start','letter-spacing="2.1"')+label(1109,350,'苏醒大厅',54,pale,'start','font-weight="600" letter-spacing="6"');
    s+=line([[1112,389],[1509,389]],'#698392',1);
    ['十二座维护舱，只有一座亮着。','到了傍晚，空无一人的街道上，','路灯依旧一盏接一盏地亮起。'].forEach((t,i)=>s+=label(1112,449+i*46,t,22,'#d5e1e9','start','letter-spacing="1.4"'));
    s+=`<g ${jump('A')}>`+rect(1112,609,266,59,'#0c1a24ce',`class="pin" stroke="${ice}" rx="3"`)+label(1149,646,'查看 G1 出发点   →',20,ice)+'</g>';
    s+=mono(1112,752,'UNITREE  G1     /     −60, 0 m',16,muted);
  }
  return svg('0 0 1600 800',s,'G1 在机器人维护厅的苏醒位置，场景静帧');
}
function details(k){
  let r=rooms[k],p=pts[k],idx=Object.keys(rooms).indexOf(k);
  return `<section><div class="inline"><span class="kicker">${r.n} &nbsp;/&nbsp; ${r.en}</span><div class="coord">
    <button id="prev" aria-label="上一个空间" data-key="${Object.keys(rooms)[(idx+7)%8]}">◁</button>
    <button id="next" aria-label="下一个空间" data-key="${Object.keys(rooms)[(idx+1)%8]}">▷</button></div></div>
    <div class="inline"><h2>${r.name}</h2><span class="coord">${p.join(', ')} m</span></div>
    <p class="focusText">${r.note}</p><p class="task">${r.task}</p>${k==='V'?'<a class="btn" href="#overlook">站到观景台上</a>':''}</section>`;
}
function aside(){
  if(tab==='iso')return `<section><div class="kicker">SECTOR &nbsp; / &nbsp; 01</div><h2>居住环内壁</h2><p>移去顶盖，沿轴向展开八个空间。红色南闸将中央大厅和货运港分开。</p><div class="index">${entries(rooms).map(([k,r])=>`<button data-key="${k}" class="${k===selected?'selected':''}"><span>${r.n}</span>${r.name}</button>`).join('')}</div></section>`+details(selected)+`<section><p class="hint">剖视图固定展示初始断电状态。选择图中任意舱室，即可在平面图中继续查看。</p><a class="btn" href="#deck">定位到首区平面</a><a class="btn" href="media/Sector.png" target="_blank">打开无标注原图</a></section>`;
  if(tab!=='deck')return '';
  const {seq,length,visible}=route();
  let choices=[['mission','线索调查'],['store','工具仓西线'],['custom','最短路径']];
  let opts=sel=>entries(rooms).map(([k,r])=>`<option value="${k}" ${sel===k?'selected':''}>${r.name}</option>`).join('');
  let walk=visible.map(k=>`<button data-key="${k}" class="${k===selected?'chosen':''}">${rooms[k].name}</button>`).join('<span>→</span>');
  return `<section>
    <div class="inline"><span class="secname">探索路线</span><span class="micro">ROUTE</span></div>
    <div id="routeModes">${choices.map(([k,name])=>`<button data-mode="${k}" class="${mode===k?'active':''}">${name}</button>`).join('')}</div>
    ${mode==='custom'?`<div id="chooser"><select aria-label="起点" id="start">${opts(start)}</select>→<select aria-label="终点" id="goal">${opts(goal)}</select></div>`:''}
    <div class="inline"><div class="dist">${length}<small> m</small></div><span class="coord">${visible.length} 个空间</span></div>
    <div id="walk">${walk}</div>
    <p class="hint">${mode==='mission'?'先到观景台寻找信号，再经东侧连廊和维修车间前往货运港。':mode==='store'?'从维护厅沿西侧通道进入工具仓。这条路不经过南闸。':start===goal?'起点和终点相同。请选择另一个空间。':'按通道中心线计算，等长路径仅展示一条。'}</p></section>
    <section class="gatebar"><div class="inline"><span class="secname">南闸供电</span>
    <button data-gate="1" role="switch" aria-checked="${gate}" class="toggle ${gate?'on':''}">${gate?'复电 · 已开':'断电 · 关闭'}<i></i></button></div>
    <p class="hint">中央大厅 → 货运港　<b style="color:${gate?mint:amber}">${gate?'45':'165'} m</b><br>切换开关可比较绕行与直达路线。</p></section>`+details(selected);
}
function render(){
  document.body.id=tab;
  document.querySelectorAll('nav a').forEach(a=>a.classList.toggle('on',a.hash==='#'+tab));
  $('canvas').innerHTML=({deck,station,iso:cutaway,wake,overlook})[tab]();
  $('info').innerHTML=aside();
  $('caption').innerHTML=({deck:'点选舱室查看线索　 /　格网 10 m　 /　距离按通道中心线计算',station:'三环空间站　 /　概念总图　 /　地球底图 NASA · GSFC',iso:'首区固定剖视　 /　初始断电状态　 /　点选标注查看舱室',wake:'Unitree G1　 /　Blender 场景静帧　 /　非策略运行画面',overlook:'04 观景台　 /　居住环内壁　 /　G1 手工摆位静帧'})[tab];
  if(tab==='overlook'){
    $('caption').textContent='观景台　 /　← → 切换镜头　 /　单击画面查看原图';
    $('actions').innerHTML='<a href="media/'+views[shot][0]+'.png" target="_blank">打开原图 ↗</a><a href="#deck">返回平面图 ↗</a>';
    return;
  }
  const file=({station:'Station',iso:'Sector',wake:'Receiver',overlook:'Overlook'})[tab];
  $('actions').innerHTML=tab==='deck'?`<button id="reset">重置路线</button><a href="maps/Deck.svg" target="_blank">矢量地图 ↗</a><a href="#iso">查看剖视 ↗</a>`:`<button id="toggle">${tags?'隐藏标注':'显示标注'}</button><a href="media/${file}.png" target="_blank">打开原图 ↗</a><a href="#deck">首区平面 ↗</a>`;
}
function reset(){mode='mission';gate=false;selected='W';start='C';goal='F';tags=true;}
document.addEventListener('click',e=>{
  const t=e.target.closest('button,[data-key],[data-gate]');
  if(!t)return;
  const d=t.dataset;
  if(d.frame!==undefined){shot=Number(d.frame);render();return;}
  if(d.gate){
    gate=!gate;
    if(mode!=='custom'){mode='custom';start='C';goal='F';selected='C';}
    
  }else if(d.key){
    if(d.key==='A'){selected='W';location.hash='deck';return;}
    selected=d.key;
  }else if(d.mode){mode=d.mode;selected=mode==='custom'?start:'W';}
  else if(t.id==='reset')reset();
  else if(t.id==='toggle')tags=!tags;
  else return;
  render();
});
document.addEventListener('keydown',e=>{
  if(tab==='overlook'&&(e.key==='ArrowRight'||e.key==='ArrowLeft')){
    e.preventDefault();shot=(shot+(e.key==='ArrowRight'?1:views.length-1))%views.length;render();return;
  }
  if((e.key==='Enter'||e.key===' ')&&e.target.matches('svg [tabindex]')){
    e.preventDefault();e.target.dispatchEvent(new MouseEvent('click',{bubbles:true}));
  }
});
document.addEventListener('change',e=>{
  if(!['start','goal'].includes(e.target.id))return;
  start=$('start').value;goal=$('goal').value;selected=goal;render();
});
function switchTab(){
  let id=location.hash.slice(1);
  const target=['last-train','seats','gravity','concept','first'].indexOf(id);
  if(target>=0){shot=target;id='overlook';}
  tab=['deck','station','iso','wake','overlook'].includes(id)?id:'deck';
  tags=true;render();
  window.scrollTo(0,0);
}
window.addEventListener('hashchange',switchTab);
switchTab();
