import sys, numpy as np, torch
sys.path.insert(0,'/tmp/eyes/stub'); sys.path.insert(0,'/tmp/eyes/pk')
from gfpgan.archs.gfpganv1_clean_arch import GFPGANv1Clean
_net=None
def load():
    global _net
    if _net is None:
        n=GFPGANv1Clean(out_size=512,num_style_feat=512,channel_multiplier=2,decoder_load_path=None,fix_decoder=False,num_mlp=8,input_is_latent=True,different_w=True,narrow=1,sft_half=True)
        sd=torch.load('/tmp/eyes/GFPGANv1.4.pth',map_location='cpu')
        n.load_state_dict(sd.get('params_ema',sd),strict=True); n.eval(); _net=n
    return _net
def restore(x):  # x: float32 (3,512,512) RGB in [-1,1]
    n=load()
    with torch.no_grad():
        y=n(torch.from_numpy(x)[None],return_rgb=False,weight=0.5)[0]
    return y[0].numpy().astype(np.float32)
