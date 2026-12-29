from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'source'))
from kit import args
if 'station' in args:
    import station
elif 'overlook' in args:
    import overlook
else:
    import sector
