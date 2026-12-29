"""Single source for the plan, the cutaway model and collision geometry. SI units."""
import math,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
rooms={};cells=[];points={};props=[]
def cell(k,x,y,u,v,c=0):
    p=[(x+c,y),(u-c,y),(u,y+c),(u,v-c),(u-c,v),(x+c,v),(x,v-c),(x,y+c)] if c else [(x,y),(u,y),(u,v),(x,v)]
    cells.append(dict(k=k,poly=p,box=(x,y,u,v),cut=c))
def room(k,cn,en,xy,box,note,action):
    rooms[k]=dict(id=k,n=f'{len(rooms)+1:02}',name=cn,en=en,note=note,task=action)
    points[k]=xy;cell(k,*box)
room('W','苏醒大厅','ROBOT CARE',(-60,0),(-78,-13,-44,13,4),'十二座维护舱里，十一座已经冷却。最后一座刚刚解锁，一台 G1 收到来自地球的维护指令。','记录起点，沿两道白色导光线向东。')
room('C','中央大厅','FORUM',(0,0),(-17,-17,17,17,7),'主屏熄灭了，通往货运港的防火闸停在半次自检中。十二年前的广播仍在柱间回响。','向上经观察廊寻找信号源，或向西折返工具仓。')
room('O','全景观察廊','GALLERY',(0,35),(-9,24,9,46,2),'廊桥越过冷却管渠。窗边的微弱白光来自环城另一侧，透过格栅在地板上缓慢移动。','在明暗交界处重新定位，保持在廊桥中线。')
room('V','倒悬城观景台','OVERLOOK',(0,58),(-29,51,29,65,4),'透过弧形长窗，城市沿内壁翻上头顶。上方三公里外，一整片住宅按时亮起了灯。','锁定对面街区的脉冲，沿外侧连廊向东折返。')
room('T','无人交通站','TRANSIT',(60,0),(45,-14,80,16,4),'末班车仍停在东侧站台。车厢空无一人，地面留着引导乘客排队的箭头。','沿站台向下，进入维修车间。')
room('R','维修车间','WORKSHOP',(60,-45),(44,-59,76,-31,4),'工具臂悬停在拆下的配电柜旁。应急回路可跨过烧毁的母线，为南闸供电。','在此设定复电事件，再从西侧进入货运港。')
room('F','无人货运港','CARGO',(0,-45),(-27,-64,27,-28,5),'起重机下还悬着一只密封箱。箱体上的轨道编号指向下一座环，发运时间却是今天。','核对货单，验证复电后是否能直达中央大厅。')
room('S','工具仓库','STORES',(-60,-45),(-74,-57,-43,-33,4),'一条窄巷穿过四排备件架。即使整片区断电，仍能从这里到达货运港。','作为西线对照，测量绕行里程与通行净空。')
points['K']=(60,58)
for name,box in [('WC',(-44,-4,-17,4)),('CT',(17,-4,45,4)),('CO',(-5,17,5,24)),('OV',(-5,46,5,51)),('WS',(-63,-33,-57,-13)),('SF',(-43,-48,-27,-42)),('FR',(27,-48,44,-42)),('RT',(57,-31,63,-14)),('CF',(-5,-28,5,-17)),('VK',(29,55,63,61)),('KT',(57,16,63,55))]:cell(name,*box)
edges=[c['k'] for c in cells if len(c['k'])==2]
# Split straight edges at all shared vertices and cancel coincident segments.
walls={}
vertices=set(p for c in cells for p in c['poly'])
for c in cells:
    p=c['poly']
    for a,b in zip(p,p[1:]+p[:1]):
        x,y=a;dx,dy=b[0]-x,b[1]-y
        def proj(t):return (t[0]-x)*dx+(t[1]-y)*dy
        sub=sorted([t for t in vertices if (t[0]-x)*dy==(t[1]-y)*dx and 0<=proj(t)<=dx**2+dy**2],key=proj)
        for i,j in zip(sub,sub[1:]):
            if (j,i) in walls:del walls[j,i]
            else:walls[i,j]=c['k']
walls=[dict(a=a,b=b,k=k) for (a,b),k in walls.items()]
def prop(k,typ,x,y,w,d,h):
    props.append(dict(k=k,t=typ,x=x,y=y,w=w,d=d,h=h))
for t in [-1,1]:
    for x in (-72,-67.8,-63.6,-56.4,-52.2,-48):prop('W','bay',x,9*t,3.1,4.8,3.65)
    for j in [-1,1]:
        prop('C','pier',10*j,10*t,2.8,2.8,5.5)
        prop('C','seat',8*j,6.6*t,4,1,1)
        prop('O','scope',6.7*j,35+6*t,1.8,5.1,1.3)
        prop('V','seat',17*j,58+t*4.1,8,1,1)
        prop('R','desk',60+j*10,-45+t*8.5,7,3.8,2.2)
        prop('T','seat',60+6*j,8*t,2.4,6,1)
        for x in (10,19):
            prop('F','crate',x*j,-45+t*9.7,7.25,4.9,3.3 if t<0 or x==10 else 6.6)
    for x in [-69,-64,-54,-48]:prop('S','rack',x,-45+t*6.5,2.9,6.8,3.1)
    prop('R','arm',60+t*5.6,-45+t*4.4,3.5,3.5,3.8)
    prop('F','crane',t*24.3,-53.8,2.8,5.1,5.9)
prop('T','train',74,1,5,23.5,3.65)
gate=dict(x=0,y=-22.5,w=10,d=1,h=4.5,edge='CF')
mission='WCOVKTRF'
def measure(seq):return sum(math.dist(points[i],points[j]) for i,j in zip(seq,seq[1:]))
def export():
    out=dict(rooms=rooms,cells=cells,edges=edges,points=points,props=props,walls=walls,gate=gate,mission=mission,wallwidth=.56,area=sum((u-x)*(v-y)-2*c['cut']**2 for c in cells for x,y,u,v in [c['box']]))
    (ROOT/'maps'/'deck.json').write_text(json.dumps(out,ensure_ascii=False,indent=1),encoding='utf8')
    print(len(cells),len(walls),out['area'],measure(mission))
    return out
if __name__=='__main__':export()
