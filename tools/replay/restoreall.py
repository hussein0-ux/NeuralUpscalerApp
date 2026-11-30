import sys,glob,numpy as np; sys.path.insert(0,'/tmp/eyes'); import gf
fs=sorted(glob.glob('/tmp/eyes/seg/in_*.f32'))
for n,f in enumerate(fs):
    o=f.replace('/in_','/out_')
    import os
    if os.path.exists(o): continue
    x=np.fromfile(f,dtype='<f4').reshape(3,512,512)
    np.asarray(gf.restore(x),dtype='<f4').tofile(o)
    if n%10==0: print(n,len(fs),flush=True)
