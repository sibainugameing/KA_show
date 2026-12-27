import numpy as np
from ..config import SR, NFFT, HOP, NMEL

def read_wav(p):
    """PCM 8/16/24/32bit と float32 を読み、モノラル44.1kHzにする"""
    b = p.read_bytes()
    if b[:4] != b"RIFF" or b[8:12] != b"WAVE": raise ValueError("WAVではありません")
    pos, fmt, data = 12, None, None
    while pos+8 <= len(b):
        tag, n = b[pos:pos+4], int.from_bytes(b[pos+4:pos+8],"little")
        chunk = b[pos+8:pos+8+n]; pos += 8+n+(n&1)
        if tag == b"fmt ": fmt = chunk
        if tag == b"data": data = chunk
    if fmt is None or data is None: raise ValueError("壊れたWAV")
    code, ch, sr = (int.from_bytes(fmt[a:z],"little") for a,z in ((0,2),(2,4),(4,8)))
    bits = int.from_bytes(fmt[14:16],"little")
    if code == 0xFFFE: code = int.from_bytes(fmt[24:26],"little")
    data = data[:len(data)//(bits//8*ch)*(bits//8*ch)]
    if code == 3: x = np.frombuffer(data,"<f4" if bits==32 else "<f8").astype(np.float32)
    elif bits == 8: x = (np.frombuffer(data,np.uint8).astype(np.float32)-128)/128
    elif bits == 24:
        a = np.frombuffer(data,np.uint8).reshape(-1,3).astype(np.int32)
        v = a[:,0]|a[:,1]<<8|a[:,2]<<16
        x = (v-((v&0x800000)<<1)).astype(np.float32)/2**23
    else: x = np.frombuffer(data,f"<i{bits//8}").astype(np.float32)/2**(bits-1)
    x = x.reshape(-1,ch).mean(1)
    return resample(x.astype(np.float32), sr)

def resample(x, sr, taps=16):
    """窓関数付きsinc補間(帯域制限)。全体FFTのような端の回り込みが無い"""
    if sr == SR or not len(x): return x.astype(np.float32)
    cut = min(1., SR/sr); half = int(np.ceil(taps/cut)); n = int(round(len(x)*SR/sr))
    pad = np.pad(x, (half, half+2)); out = np.empty(n, np.float32); k = np.arange(-half+1, half+1)
    for a in range(0, n, 65536):
        t = np.arange(a, min(a+65536,n))*(sr/SR); base = np.floor(t).astype(int)
        d = (t-base)[:,None]-k
        h = cut*np.sinc(cut*d)*(.5+.5*np.cos(np.pi*np.clip(d/half,-1,1)))
        out[a:a+len(t)] = (pad[np.minimum(base[:,None]+k+half, len(pad)-1)]*h).sum(1)
    return out

def melbank():
    mel = lambda f: 2595*np.log10(1+f/700)
    pts = 700*(10**(np.linspace(mel(40),mel(16000),NMEL+2)/2595)-1)
    f = np.linspace(0,SR/2,NFFT//2+1)
    return np.stack([np.maximum(0,np.minimum((f-a)/(b-a),(c-f)/(c-b))) for a,b,c in zip(pts,pts[1:],pts[2:])]).astype(np.float32)
MB = melbank()

def logmel(x):
    pad = np.pad(x, NFFT//2); win = np.hanning(NFFT+1)[:-1]
    fr = np.lib.stride_tricks.sliding_window_view(pad, NFFT)[::HOP][:1+len(x)//HOP]
    mag = np.abs(np.fft.rfft(fr*win, axis=1)).astype(np.float32)
    return ((np.log(mag@MB.T+1e-5)+5)/3).astype(np.float32)

def f0_track(x):
    pad = np.pad(x,(NFFT//2,NFFT//2)); win = np.hanning(NFFT)
    acf = lambda a: np.fft.irfft(np.abs(np.fft.rfft(a,2*NFFT))**2)[...,:NFFT]
    wa = acf(win); wa /= wa[0]
    lo, hi = SR//1100, SR//55; out = np.zeros(1+len(x)//HOP, np.float32)
    for i in range(len(out)):
        fr = pad[i*HOP:i*HOP+NFFT]
        if np.sqrt(np.mean(fr**2)) < .005: continue
        r = acf((fr-fr.mean())*win); r = r/(r[0]+1e-12)/np.maximum(wa,1e-3)
        s = r[lo:hi]; pk = np.where((s[1:-1]>s[:-2])&(s[1:-1]>=s[2:]))[0]+1
        if not len(pk) or s[pk].max() < .45: continue
        k = pk[s[pk] >= .85*s[pk].max()][0]
        a,b,c = s[k-1],s[k],s[k+1]; d = .5*(a-c)/(a-2*b+c-1e-12)
        out[i] = SR/(lo+k+d)
    return out

