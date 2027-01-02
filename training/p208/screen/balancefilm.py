"""Same four-panel protocol and initial state as Main, rightmost robot uses Balance."""
import reels as r
if __name__=='__main__':
    r.TAGS[-1]='Balance'
    r.NAMES['Balance']='P2.0.8'
    r.MODE['Balance']='稳态候选'
    r.COL['Balance']='#65F0C4'
    r.make(2188005,'Balance')
