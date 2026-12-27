import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from ...config import SR, NFFT, HOP, NMEL
from ...dsp.audio import melbank
from ...utau.phoneme import CONS, VOWS

DEV = "cuda" if torch.cuda.is_available() else "cpu"
MB = torch.from_numpy(melbank())

def stft(x, n=NFFT, hop=HOP):
    return torch.stft(x,n,hop,window=torch.hann_window(n,device=x.device),return_complex=True,pad_mode="constant")

class Net(nn.Module):
    def __init__(s, i, o, h=192, layers=6):
        super().__init__()
        s.inp = nn.Conv1d(i,h,1)
        s.blocks = nn.ModuleList(nn.Conv1d(h,2*h,5,padding=2*2**(k%3),dilation=2**(k%3)) for k in range(layers))
        s.out = nn.Conv1d(h,o,1); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
    def forward(s, x):
        x = s.inp(x)
        for b in s.blocks: x = x + F.glu(b(x),1)
        return s.out(x)

class AVT(nn.Module):
    def __init__(s):
        super().__init__()
        s.cons, s.vow = nn.Embedding(len(CONS),24), nn.Embedding(len(VOWS),24)
        s.anchor = nn.Linear(2*NMEL,64)          # Voice Anchor Encoder
        C = 24+24+64+4
        s.traj = Net(NMEL+C+1, NMEL)             # Trajectory Generator (Flow Matching)
        s.detail = Net(NMEL+C, NMEL, 128, 4)     # Acoustic Generator: 細部
        s.voc = Net(NMEL+2, NFFT//2+1, 256)  # Neural Source-Filter Decoder
    def cond(s, c, v, anc, extra):  # extra: [B,4,T]
        return torch.cat([s.cons(c).mT, s.vow(v).mT, s.anchor(anc.mT).mT, extra],1)
    def decode(s, mel, f0):
        """F0から作ったパルス列+雑音を、ネットワークが予測する最小位相フィルタに通す"""
        B,_,T = mel.shape; n = (T-1)*HOP
        hz = F.interpolate(f0[:,None],size=n,mode="linear",align_corners=True)[:,0]
        gate = F.interpolate((f0>0).float()[:,None],size=n)[:,0]
        hz = torch.where(gate>0, hz.clamp(min=55), hz)
        ph = torch.cumsum(hz.double()/SR,1)
        pulse = torch.zeros_like(hz)
        pulse[:,1:] = (torch.floor(ph[:,1:])>torch.floor(ph[:,:-1])).float()
        src = pulse*gate*torch.sqrt(SR/hz.clamp(min=55)) + torch.randn_like(hz)*(.03+.97*(1-gate))
        E = stft(src)/np.sqrt(NFFT*.375)
        feat = torch.cat([mel, torch.log2(f0.clamp(min=55)/220)[:,None], (f0>0).float()[:,None]],1)
        g = s.voc(feat)
        lin = mel*3-5
        w = MB.to(mel.device); w = w/(w.sum(0,keepdim=True)+1e-8)
        env = torch.einsum("mf,bmt->bft", w, lin - torch.log(MB.to(mel.device).sum(1))[None,:,None])
        # 最小位相フィルタ: 位相を振幅から決めるので、F0(音程)が崩れない
        cep = torch.fft.irfft((env+g).clamp(-12,7).mT, NFFT)
        lift = torch.zeros(NFFT,device=mel.device); lift[0] = lift[NFFT//2] = 1; lift[1:NFFT//2] = 2
        S = torch.exp(torch.fft.rfft(cep*lift).mT)*E
        return torch.istft(S,NFFT,HOP,window=torch.hann_window(NFFT,device=mel.device),length=n)

def smooth(m): return F.avg_pool2d(m[:,None],(9,1),1,(4,0),count_include_pad=False)[:,0]

def extras(f0, pos, isv, vol):
    return np.stack([np.log2(np.maximum(f0,55)/220), (f0>0), pos, isv*vol]).astype(np.float32)

