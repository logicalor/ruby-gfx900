# python3 -I bf16_scan.py MMPROJ.gguf: how many bf16 weights fp16 cannot hold (stdlib only, CPU only)
import struct, sys, mmap
from array import array
from collections import Counter
f = open(sys.argv[1], 'rb'); m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ); p = 0
def rd(fmt):
    global p
    v = struct.unpack_from('<' + fmt, m, p); p += struct.calcsize('<' + fmt); return v[0]
def s():
    global p
    n = rd('Q'); p += n; return m[p - n:p].decode('utf8', 'replace')
def val(t):
    if t == 8: return s()
    if t == 9:
        e, n = rd('I'), rd('Q'); return [val(e) for _ in range(n)]
    return rd({0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}[t])
assert m[:4] == b'GGUF'; p = 4; rd('I'); nt, nkv = rd('Q'), rd('Q'); kv = {}
for _ in range(nkv): k = s(); kv[k] = val(rd('I'))
T = []
for _ in range(nt):
    name = s(); dims = [rd('Q') for _ in range(rd('I'))]; ty = rd('I'); off = rd('Q'); n = 1
    for d in dims: n *= d
    T.append((name, n, ty, off))
al = kv.get('general.alignment', 32); base = (p + al - 1) // al * al
f32 = lambda u: struct.unpack('<f', struct.pack('<I', u << 16))[0]
c = Counter(); tensors = 0
for name, n, ty, off in T:
    if ty != 30: continue                       # GGML_TYPE_BF16
    a = array('H'); a.frombytes(m[base + off:base + off + 2 * n]); c.update(a); tensors += 1
tot = sum(c.values()); sub = lost = zero = big = 0
for u, k in c.items():
    v = abs(f32(u & 0x7fff))
    if v == 0: continue
    if v >= 65520: big += k; continue
    h = struct.unpack('<e', struct.pack('<e', v))[0]
    sub += k * (v < 2 ** -14); lost += k * (h != v); zero += k * (h == 0)
print(kv.get('clip.vision.projector_type', kv.get('clip.projector_type')), f'{tensors} bf16 tensors, {tot} weights')
print(f'0 < |w| < 6.1e-5: {sub}   changed by fp16: {lost}   of those flushed to 0: {zero}   overflow: {big}')
