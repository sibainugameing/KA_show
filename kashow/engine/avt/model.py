"""Trajectory Generator: 接続部の不自然さを直す差分ネットワーク"""
import torch, torch.nn as nn, torch.nn.functional as F
from ...utau.phoneme import CONS, VOWS

class Trajectory(nn.Module):
    def __init__(self, h=160):
        super().__init__()
        self.c, self.v = nn.Embedding(len(CONS),16), nn.Embedding(len(VOWS),16)
        self.inp = nn.Conv1d(128+32+1,h,1)
        self.blocks = nn.ModuleList(nn.Conv1d(h,2*h,5,padding=2*d,dilation=d) for d in (1,2,4,1,2,4))
        self.out = nn.Conv1d(h,128,1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)  # 初期状態は無補正
    def forward(self, mel, cons, vow, join):
        """mel [B,T,128] → 補正後。join が0の場所は録音の特徴のまま"""
        x = torch.cat([(mel.mT+5)/3, self.c(cons).mT, self.v(vow).mT, join[:,None]],1)
        x = self.inp(x)
        for b in self.blocks: x = x+F.glu(b(x),1)
        delta = (torch.tanh(self.out(x))*2).mT
        delta = torch.where(mel < -9, delta.clamp(max=0), delta)   # 無音に音を足さない
        return mel+delta*join[...,None]
