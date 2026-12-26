"""How well does an old depth picture fit the current frame? No models: a recorded clip has the true depth of every frame.

    .venv/bin/python scripts/check_old_depth.py sample-gaze 1.5        # clip in data/, age of the depth in seconds

still: used as it is. face: moved along with the face. flow: carried by the picture's motion (scripts/live.py). Lost and extra: percent of
the cut-out, against the cut-out made with the frame's own depth. sample-gaze and sample02, 0.5 and 1.5 s: about 10 s each.
"""
import os, sys, time

import cv2
import numpy as np

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "")
def cut(mask,dep,mesh,w,h): # the page's rule: person model AND nearer than 0.68 x the face's depth
    H,W=dep.shape; p=mesh[::6,:2]; v=dep[np.clip((p[:,1]/h*H).astype(int),0,H-1),np.clip((p[:,0]/w*W).astype(int),0,W-1)]
    return (cv2.resize(mask,(W,H))>150)&(dep>np.median(v)*.68)
for clip,lag in ((sys.argv[1],float(sys.argv[2])),):
    z=np.load(R+clip+"/raw.npz"); D=z["depth"]; M=z["mask"].reshape(-1,256,256); L=z["mesh"].reshape(-1,468,3); ok=z["ok"].ravel()>0; fps=1/np.median(np.diff(z["t"].ravel())); n=len(ok); D=D.reshape(n,*D.shape[-2:])
    lo=np.percentile(D[::20],.2); s0=cv2.imread(R+clip+"/frames/00000.jpg"); h,w=s0.shape[:2]; H,W=D.shape[1:]; k=int(lag*fps)
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST); g=lambda i:cv2.cvtColor(cv2.imread(R+clip+"/frames/%05d.jpg"%i,cv2.IMREAD_REDUCED_COLOR_4),cv2.COLOR_BGR2GRAY); res={"still":[],"face":[],"flow":[],"flow+face":[]}; tm=[]
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
    for i in range(k,n,max(4,n//70)):
        j=i-k
        if not(ok[i] and ok[j]): continue
        d=(D[j]-lo).astype(np.float32); true=cut(M[i],(D[i]-lo).astype(np.float32),L[i],w,h)
        m,_=cv2.estimateAffinePartial2D((L[j][:,:2]*W/w).astype(np.float32),(L[i][:,:2]*W/w).astype(np.float32),method=cv2.LMEDS)
        face=cv2.warpAffine(d,m,(W,H),borderMode=cv2.BORDER_REPLICATE)
        a,b=(cv2.resize(g(q),(384,216),interpolation=cv2.INTER_AREA) for q in (i,j)); t=time.perf_counter(); f=dis.calc(a,b,None); f=cv2.resize(f,(W,H)); f[...,0]*=W/384; f[...,1]*=H/216; fl=cv2.remap(d,xx+f[...,0],yy+f[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); tm.append((time.perf_counter()-t)*1e3)
        for name,q in (("still",d),("face",face),("flow",fl),("flow+face",np.maximum(fl,face))):
            c=cut(M[i],q,L[i],w,h); res[name].append(((true&~c).sum()/true.sum()*100,(c&~true).sum()/true.sum()*100))
    print(clip,"lag",lag,"s, frames",len(tm),"flow %.1f ms"%np.median(tm))
    for a,v in res.items(): v=np.array(v); print("  %-10s lost %% median %.1f p90 %.1f max %.1f | extra %% median %.1f p90 %.1f"%(a,*np.percentile(v[:,0],[50,90,100]),*np.percentile(v[:,1],[50,90])))
