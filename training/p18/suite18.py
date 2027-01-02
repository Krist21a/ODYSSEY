"""Unseen test sequences. No scenario identifiers are passed to a controller."""
from space18 import *
GROUPS=['reach','open','corner','pause','rapid','force']
def heldout_actions():
    for g,category in enumerate(GROUPS):
        for j in range(12):
            seed=2884000+g*100+j
            rng=np.random.default_rng(seed+12017)
            def span(lo,hi):return int(rng.integers(lo,hi+1))
            d=1 if j%2==0 else -1
            v=float(rng.uniform(.168,.245));w=float(rng.uniform(.171,.261))*d
            arm=1 if j%2==0 else 2
            pulses=[]
            if category=='reach':
                parts=[(span(106,129),v,0.),(span(81,112),v*.87,w),(span(73,95),.21,0.)]
                seq=[arm,5-arm,7];times=[(74,98),(83,102),(82,98)]
            elif category=='open':
                parts=[(span(88,123),v,0.),(span(89,115),.192,0.),(span(105,138),.217,-w*.75)]
                seq=[7,5,6,arm];times=[(77,93),(83,97),(71,95),(67,89)]
            elif category=='corner':
                parts=[(span(78,93),v,0.),(span(95,121),.182,w),(span(103,123),.223,-w)]
                seq=[4 if d>0 else 3,2 if d>0 else 1,3 if d>0 else 4,7];times=[(76,88),(63,87),(74,90),(60,78)]
            elif category=='pause':
                parts=[(span(110,129),v,w*.65),(span(84,96),0.,0.),(span(129,152),v*.94,-w)]
                seq=[5,7 if j%3 else 6,arm,3 if j%2 else 4];times=[(83,104),(90,105),(71,92),(77,96)]
            elif category=='rapid':
                parts=[(span(90,125),v,-w*.65),(span(87,119),v*1.1,w*.64),(span(61,83),.213,0.)]
                seq=list(rng.permutation([1,2,3,4,5,6,7]))
                times=[(30,54)]*7
            else:
                parts=[(span(87,114),v,w if j%3 else 0.),(span(110,132),.199,-.7*w),(span(55,76),.175,0.)]
                seq=[arm,6 if j%3 else 5,7,5-arm]
                times=[(70,84),(64,89),(69,81),(62,78)]
                pulses=[(span(92,189),float(rng.uniform(4.2,7.55)),float(rng.uniform(-180.,180.)))]
            spec=motion(seed,parts,pulses,float(rng.uniform(.412,.811)),25,span(100,113))
            tick=span(29,49);last=spec['b']+span(-9,16)
            cues=[]
            for code,lim in zip(seq,times):
                end=min(tick+span(*lim),last)
                if tick>=end-13:break
                cues.append([tick,end,int(code)]);tick=end
            spec['cues']=cues
            yield category,spec
def heldout_walking():
    from p17e.protocol import heldout
    for group,spec in heldout():
        if spec['terrain']=='flat':yield group,spec
