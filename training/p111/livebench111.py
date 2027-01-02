"""Reproduce the three time-paced full-route controller checks."""
from live111 import demo,save,R
if __name__=='__main__':
    runs=[demo(6968105),demo(7271000,arms='adaptive'),demo(7271000,arms='off')]
    assert all(r['verified'] for r in runs)
    save(R/'multi_live.json',runs)
