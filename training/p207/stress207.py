from eval207 import *
if __name__=='__main__':
    cases=[case(i,.448,20.) for i in range(2179000,2179100)]
    put(R/'stress20_cases.json',cases)
    run('frozen','Fast20',cases,6)
