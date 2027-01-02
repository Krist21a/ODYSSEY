"""P205 dry developer sweep; results up to the docking test only."""
from study import *
grid={
  'reverse':dict(gain=-.58,speedterm=-.040),
  'extend':dict(gain=0.,speedterm=0.,press=.046),
  'combined':dict(gain=-.4,speedterm=-.026,press=.04),
  'light':dict(gain=-.2,speedterm=-.011,press=.016),
  'leading':dict(gain=0.,speedterm=0.,press=-.036),
}
if __name__=='__main__':sweep(grid,[2160211,2160207,2160202,2160201,2160208],'tune',True)
