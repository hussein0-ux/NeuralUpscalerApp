import sys, os, subprocess, numpy as np, cv2
sys.path.insert(0,'/tmp/eyes'); import gf
J='/home/claude/neuralupscalerapp'
CP='/tmp/eyes/jc'
def run(frame_png, tag, amt=1.0, rep=1.0, out_png=None):
    img=cv2.imread(frame_png); H,W=img.shape[:2]
    det=cv2.FaceDetectorYN.create('/tmp/eyes/yunet.onnx','',(W,H),0.5,0.3,50)
    _,faces=det.detect(img)
    d=f'/tmp/eyes/work_{tag}'; os.makedirs(d,exist_ok=True)
    lines=[] if faces is None else [' '.join(f'{v:.3f}' for v in f[:15]) for f in faces[:3]]
    open(d+'/dets.txt','w').write('\n'.join(lines))
    if not lines: print(tag,'no faces'); return
    subprocess.run(['java','-cp',CP,'com.neuralupscaler.app.PipelineReplay','stage1',frame_png,d+'/dets.txt',d],check=True)
    for k in range(len(lines)):
        x=np.fromfile(f'{d}/in_{k}.f32',dtype='<f4').reshape(3,512,512)
        np.asarray(gf.restore(x),dtype='<f4').tofile(f'{d}/out_{k}.f32')
    out_png=out_png or f'{d}/strip.png'
    r=subprocess.run(['java','-cp',CP,'com.neuralupscaler.app.PipelineReplay','stage2',frame_png,d+'/dets.txt',d,out_png,str(amt),str(rep)],capture_output=True,text=True,check=True)
    print(tag, r.stdout.strip())
if __name__=='__main__':
    run(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv)>3 else 1.0, float(sys.argv[4]) if len(sys.argv)>4 else 1.0)
