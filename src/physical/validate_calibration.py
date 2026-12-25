import argparse,csv,numpy as np
from process_episode import project
p=argparse.ArgumentParser();p.add_argument('calibration');p.add_argument('checks',help='CSV u,v,x_m,y_m independent points');a=p.parse_args();d=np.load(a.calibration);r=np.loadtxt(a.checks,delimiter=',',skiprows=1).reshape(-1,4);assert len(r)>=3;g=project(r[:,:2],d['H']);e=np.linalg.norm(g-r[:,2:],axis=1)*1000
print('Independent point errors mm:',e);print('RMS mm:',np.sqrt(np.mean(e**2)),'max mm:',max(e));print('No automatic certification; inspect spatial coverage and measurement uncertainty.')
