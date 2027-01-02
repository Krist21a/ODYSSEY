from study import *
grid={'place':dict(mode='place'),'narrow':dict(mode='place',width_goal=.143,width_gain=.24,capture=.055),'follow':dict(mode='place',width_gain=.12,capture=.17)}
if __name__=='__main__':sweep(grid,[2160211,2160207,2160202,2160201,2160208,2160200,2160203,2160204,2160205,2160206,2160209,2160210],'placement')
