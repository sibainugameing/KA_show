import unittest
import numpy as np
from kashow.utau.phoneme import phon
from kashow.utau.timing import arrange
from kashow.utau.ust import parse_ust
from kashow.dsp.audio import resample, f0_track

def entry(pre=100, ovl=30): return dict(alias="か", pre=pre, overlap=ovl)
def run(notes, e=None): return arrange({"entries":[e or entry()]}, notes, lambda *a:(0,1.), phon)[0]
def note(dur, num=60, **kw): return dict(lyric="か" if num else "R", num=num, dur=dur, vol=1, **kw)

class CoreTest(unittest.TestCase):
    def test_phonemes(self):
        for k,v in {"し":("sh","i"),"ち":("ch","i"),"つ":("ts","u"),"じ":("j","i"),"ふ":("f","u"),"しゃ":("sh","a"),"きょ":("ky","o"),"ん":("","N"),"a き":("k","i")}.items():
            self.assertEqual(phon(k), v, k)
    def test_preutterance_on_beat(self):
        u = run([note(.5,None), note(.5)])[0]
        self.assertAlmostEqual(u["on"], .5); self.assertAlmostEqual(u["start"], .4)
    def test_short_previous_note(self):
        a, b = run([note(.1), note(.5)])
        self.assertAlmostEqual(b["pre"]-b["ovl"], .05); self.assertGreater(b["stp"], 0)
    def test_velocity_scales_override(self):
        u = run([note(.5,None), note(.5, vel=200, pre=.1)])[0]
        self.assertAlmostEqual(u["pre"], .05)
    def test_sokuon_is_silent(self):
        self.assertEqual(len(run([note(.5), dict(note(.2), lyric="っ"), note(.5)])), 2)
    def test_tempo_persists(self):
        raw = "[#0000]\nTempo=60\nLength=480\nLyric=a\nNoteNum=60\n[#0001]\nLength=480\nLyric=a\nNoteNum=60\n"
        self.assertEqual([n["dur"] for n in parse_ust(raw.encode())["notes"]], [1,1])
    def test_resample_keeps_tone(self):
        for sr in (22050, 48000, 96000):
            y = resample(np.sin(2*np.pi*1000*np.arange(sr)/sr).astype(np.float32), sr)
            want = np.sin(2*np.pi*1000*np.arange(len(y))/44100)
            self.assertLess(np.abs(y-want)[500:-500].max(), .01, sr)
    def test_silence_is_unvoiced(self):
        self.assertEqual(f0_track(np.zeros(8192, np.float32)).max(), 0)

if __name__ == "__main__": unittest.main()
