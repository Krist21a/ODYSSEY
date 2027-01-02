from study import *
grid={'reverse':dict(gain=-.58,speedterm=-.040),'damp':dict(gain=-1.10,speedterm=-.084),'softer':dict(gain=-.54,speedterm=-.054,ankle=.62)}
if __name__=='__main__':sweep(grid,[2160211,2160207,2160202,2160201,2160208,2160200,2160203,2160204,2160205,2160206,2160209,2160210],'reverse')
