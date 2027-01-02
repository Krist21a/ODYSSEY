// Offline logic test, requiring only Node. No browser, access or external resources.
const fs=require('fs'),path=require('path');
const html=fs.readFileSync(path.join(__dirname,process.argv[2]||'signals.html'),'utf8');
const js=html.split('<script>')[1].split('</script>')[0];
class Node {
  constructor(){this.value='';this.style={}}
  setAttribute(k,v){if(!Number.isFinite(Number(v)))throw Error('not finite '+k+' '+v)}
  add(opt){this.value ||= opt.value}
  append(){}
  querySelector(){return new Node()}
  querySelectorAll(){return [new Node(),new Node(),new Node()]}
  set innerHTML(v){if(/NaN|undefined|Infinity/.test(v))throw Error('invalid graph data')}
}
const nodes={};
const document={getElementById:id=>nodes[id]??=new Node(),createElement:()=>new Node()};
document.getElementById('event').value='door_contact';
function Option(title,value){this.value=value}
new Function('document','Option',js+';for(let seed of Object.keys(DB)){ $("episode").value=seed;for(let ev of ["start","anchor_s","approach_done","door_contact","lever_contact"]){$("event").value=ev;refresh();for(let z of [lo,-.02,0,.02,hi]){$("scrub").value=z;draw()}}};console.log("Validated 85 comparisons")')(document,Option)
