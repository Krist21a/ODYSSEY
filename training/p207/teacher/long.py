"""Independent 20 m P206 set. Do not alter baseline_cases.json."""
from baseline import out,flatcase,put,ProcessPoolExecutor,baseline
if __name__=='__main__':
    cases=[flatcase(i,20.,.405) for i in range(2177100,2177104)]
    put(out/'run'/'baseline_long.json',cases)
    with ProcessPoolExecutor(2) as ex:
        for row in ex.map(baseline,cases):print(row,flush=True)
