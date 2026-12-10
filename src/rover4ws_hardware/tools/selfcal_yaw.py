import sys, numpy as np, cv2, glob
d=np.load(sorted(glob.glob('recordings/selfcal-turns-*.npz'))[-1]); F,T,E=d['frames'],d['times'],d['events']; t0=T[0]
f=390.0; win=cv2.createHanningWindow((640,150),cv2.CV_64F); cum=0; ang=[]
for i in range(1,len(F)):
    (dx,dy),r=cv2.phaseCorrelate(F[i-1][20:170].astype(np.float64),F[i][20:170].astype(np.float64),win)
    if T[i]-T[i-1]>0.3: print(f'  stream gap at {T[i]-t0:.2f}s ({T[i]-T[i-1]:.2f}s)')
    cum+=np.degrees(np.arctan(dx/f)); ang.append((T[i]-t0,cum))
for t,l,r in E[:4]: print(f'cmd {t-t0:.2f} M{int(l)},{int(r)}')
A=np.array(ang)
print(' '.join(f'{tt:.1f}:{A[np.argmin(abs(A[:,0]-tt)),1]:.0f}' for tt in np.arange(0,A[-1,0],0.5)))
