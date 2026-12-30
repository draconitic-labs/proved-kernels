"""Write a random quantized matrix and a vector.

python3 make_input.py q8_0|q4_k ROWS GROUPS PADDING SEED OUT
"""
import random, struct, sys

form, (rows, groups, pad, seed), target = sys.argv[1], map(int, sys.argv[2:6]), sys.argv[6]
r = random.Random(seed)
block, wide = {'q8_0': (34, 32), 'q4_k': (144, 256)}[form]
stride = block * groups + pad

def scale(i):
    # Every 64th block has an edge case: zero, the smallest and largest subnormals, the largest half.
    if i % 64 == 63:
        return r.choice([0x0000, 0x8000, 0x0001, 0x03FF, 0x7BFF, 0xFBFF])
    return struct.unpack('<H', struct.pack('<e', r.uniform(-0.004, 0.004)))[0]

def one(i):
    if form == 'q8_0':
        return struct.pack('<H', scale(i)) + r.randbytes(32)
    return struct.pack('<HH', scale(i), scale(i)) + r.randbytes(140)

with open(target, 'wb') as f:
    f.write(struct.pack('<III', groups, stride, rows))
    for row in range(rows):
        f.write(b''.join(one(row * groups + g) for g in range(groups)) + r.randbytes(pad))
    f.write(struct.pack(f'<{wide * groups}f', *(r.gauss(0, 1) for _ in range(wide * groups))))
