"""Paired activation test with identical pre-command state, one actual change per clip."""
from pilot_transition import *
def one(gesture,announced,shift=0):
    t=40
    s=motion(8257110+gesture,[(50,.208,0.)],mu=.525,start=25,stop=33)
    s['cues']=[[t+shift,74,gesture]]
    cues=schedule(s)
    class Ctrl(Controller):
        def __init__(self,_):
            super().__init__();self.actor=Transition(self.actor);self.i=0
        def act(self,e,v,w,cue):
            msg=event(cues,self.i)
            if announced and msg:self.actor.announce(*msg)
            self.i+=1
            return super().act(e,v,w,cue)
    return rollout(s,Ctrl)
def check():
    results=[]
    for g in range(1,8):
        a=one(g,True);b=one(g,False);c=one(g,False,shift=6)
        t=40
        for key in ('q','ctrl','u'):
            np.testing.assert_array_equal(getattr(a,key)[:t-7+1],getattr(b,key)[:t-7+1])
            np.testing.assert_array_equal(getattr(c,key)[:t+1],getattr(b,key)[:t+1])
        # A state at sample t is the last state before the scheduled cue is processed.
        px=np.degrees(np.max(np.abs(a.q[:t+1,22:]-b.q[:t+1,22:]),axis=1))
        command=np.degrees(np.max(np.abs(a.ctrl[:t+1,15:]-b.ctrl[:t+1,15:]),axis=1))
        assert np.any(command>0.)
        ix=np.flatnonzero(px>.05)
        results.append([g,round(px[-1],4),int((t-ix[0])*20) if len(ix) else None])
    print('cue / largest arm joint difference at cue switch deg / lead over .05 deg in ms',results)
    assert event([0]*13+[1],0) is None
    assert event([0]*12+[1],0)==(1,12)
    print('Passed causal prefixes and horizon boundary')
if __name__=='__main__':check()
