"""Compute only a collision-free approach and lift. Abort on any fixture contact.
No cabinet-specific calibration trace or lever observations are used."""
from transfer213 import *
def pre13(i,g):return W13/'prefix'/f'{i}_{g}_kin.npz'
def prep13(args):
    i,g=args;p=pre13(i,g)
    if not p.exists():
        if g=='P204':
            sys.path.insert(0,str(P13.parent/'p204'))
            from control204 import run204
            runner=run204
        else:runner={'P205':balanced,'P206':run206}[g]
        import importlib
        mod=importlib.import_module({'P204':'control204','P205':'control205','P206':'control206'}[g])
        original=mod.feet_down;oldarm=mod.ContinuousEarly
        begun=[False]
        class Stage(oldarm):
            def seed(self,*args):
                begun[0]=True;return super().seed(*args)
        def estimate(m,d,feet):
            if not begun[0]:return original(m,d,feet)
            # Foot kinematics over the known floor. No contact indices or forces.
            return d.geom_xpos[feet,2]-m.geom_size[feet,0] <= .0005
        mod.feet_down=estimate;mod.ContinuousEarly=Stage
        try:r=runner(nominal(i),limit=1.,dest=p)
        finally:mod.feet_down=original;mod.ContinuousEarly=oldarm
        assert begun[0]
    with np.load(p) as z:
        assert not np.any(z['contacts2']) and not len(z['fixture_contacts'])
        assert z['phase'][-1]=='lift',z['phase'][-1]
        return i,g,len(z['ctrl']),round(np.linalg.norm(z['qvel'][-1,:2]),4),z['contact'][-1].any(1).all()
def fresh():
    return [(i,g) for i in range(2533100,2533106) for g in ('P205','P206','P204')]
if __name__=='__main__':
    items=[(i,'P206') for i in [2522602,2522606,2522601,2522600]]+[(2522600,'P205')]+fresh()
    jobs13(prep13,items,'prefix',3)
