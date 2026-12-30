"""Run Frost's CUDA C++ kernel on the same input, on an NVIDIA or an AMD card.

python3 original.py FROST_CHECKOUT nvidia|amd q8_0|q4_k INPUT OUTPUT [TIMED_PASSES]

NVRTC is the path of libnvrtc.so.13 if the loader can't find it. AMD_ARCH is the AMD chip, gfx1011 by default.
"""
import ctypes as C, os, struct, sys, time
from pathlib import Path
frost, card, form, source, target = sys.argv[1:6]
passes = int(sys.argv[6]) if len(sys.argv) > 6 else 0
entry, block, wide = {'q8_0': (b'gguf8', 34, 32), 'q4_k': (b'gguf12', 144, 256)}[form]
hip, P, ref = card == 'amd', C.c_void_p, C.byref
def check(code, what):
    if code: raise SystemExit(f'{what} returned {code}')
drv = C.CDLL('libamdhip64.so.7' if hip else 'libcuda.so.1')
def call(fn, *a): check(getattr(drv, ('hip' if hip else 'cu') + fn)(*a), fn)
if hip: call('SetDevice', 0)
else:
    call('Init', 0); ctx = P(); call('DevicePrimaryCtxRetain', ref(ctx), 0); call('CtxSetCurrent', ctx)
name = C.create_string_buffer(256); call('DeviceGetName', name, 256, 0)
code = (Path(frost) / 'kernels/projection.cu').read_bytes()
grid = (Path(frost) / 'kernels/iq3s.in').read_bytes().split(b'\n[\n', 1)[1].split(b']', 1)[0]
code = code.replace(b'/* IQ3S_GRID */', grid)
if hip:
    lib, pre, opt = C.CDLL('libhiprtc.so.7'), 'hiprtc', [b'--gpu-architecture=' + os.environ.get('AMD_ARCH', 'gfx1011').encode(), b'-ffp-contract=off', b'-O3']
    code = (Path(frost) / 'bench/hip.h').read_bytes() + code.replace(
        b'float v;\n    asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(*(const u16 *)p));\n    return v;',
        b'return (float)*(const _Float16 *)p;')
else:
    lib, pre, opt = C.CDLL(os.environ.get('NVRTC', 'libnvrtc.so.13')), 'nvrtc', [b'--gpu-architecture=compute_80', b'--fmad=false']
f = lambda n: getattr(lib, pre + n)
prog = P(); check(f('CreateProgram')(ref(prog), code, b'projection.cu', 0, None, None), 'CreateProgram')
rc = f('CompileProgram')(prog, len(opt), (C.c_char_p * len(opt))(*opt))
def out(kind):
    n = C.c_size_t(); check(f(f'Get{kind}Size')(prog, ref(n)), kind)
    b = C.create_string_buffer(n.value); check(f('Get' + kind)(prog, b), kind); return b
if rc: raise SystemExit(out('ProgramLog').value.decode()[:4000])
image = out('Code' if hip else 'PTX').raw
m, fn = P(), P(); call('ModuleLoadData', ref(m), image); call('ModuleGetFunction', ref(fn), m, entry)
data = Path(source).read_bytes()
groups, stride, rows = struct.unpack('<III', data[:12])
w, x = data[12:12 + rows * stride], data[12 + rows * stride:]
def up(b):
    p = P(); n = C.c_size_t(len(b)); call('Malloc' if hip else 'MemAlloc_v2', ref(p), n)
    call('Memcpy', p, b, n, 1) if hip else call('MemcpyHtoD_v2', p, b, n); return p
args = [up(w), up(x), up(bytes(4 * rows)), C.c_int(wide * groups), C.c_int(stride), C.c_int(rows)]
slots = (P * 6)(*[C.addressof(v) for v in args])
def run():
    start = time.perf_counter()
    call('ModuleLaunchKernel' if hip else 'LaunchKernel', fn, -(-rows // 8), 1, 1, 256, 1, 1, 0, None, slots, None)
    call('DeviceSynchronize') if hip else call('CtxSynchronize')
    return rows * stride / (time.perf_counter() - start) / 1e9
run()
speeds = sorted(run() for _ in range(passes))
if passes: print(f'{form}: {speeds[passes // 2]:.1f} GB/s, middle of {passes} passes')
y = C.create_string_buffer(4 * rows); n = C.c_size_t(4 * rows)
call('Memcpy', y, args[2], n, 2) if hip else call('MemcpyDtoH_v2', y, args[2], n)
Path(target).write_bytes(y.raw); print(f'{form}: {rows} rows on {name.value.decode()}')
