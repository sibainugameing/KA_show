import re

NOTES = {"C":0,"D":2,"E":4,"F":5,"G":7,"A":9,"B":11}
def midi(s):
    m = re.fullmatch(r"([A-G])([#b]?)(-?\d)",s)
    if not m: raise ValueError(f"音名が不正です: {s}")
    return NOTES[m[1]]+{"#":1,"b":-1,"":0}[m[2]]+12*(int(m[3])+1)

def note_name(n): return ["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"][n%12]+str(n//12-1)

