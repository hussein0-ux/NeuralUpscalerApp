import cv2,glob
fs=sorted(glob.glob('/tmp/eyes/seg/f_*.png'))
img=cv2.imread(fs[0]); H,W=img.shape[:2]
det=cv2.FaceDetectorYN.create('/tmp/eyes/yunet.onnx','',(W,H),0.5,0.3,50)
n=0
for i,f in enumerate(fs):
    _,faces=det.detect(cv2.imread(f))
    lines=[] if faces is None else [' '.join(f'{v:.3f}' for v in x[:15]) for x in faces[:3]]
    open(f'/tmp/eyes/seg/dets_{i:04d}.txt','w').write('\n'.join(lines)); n+=len(lines)
print('frames',len(fs),'faces',n)
