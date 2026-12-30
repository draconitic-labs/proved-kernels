"""Plant one mistake at a time in a copy of the kernels, and check that Lean refuses each one.

Run it from the repository's folder: python3 tests/mistakes.py
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

MISTAKES = [
    ('q8_0', 'one row too many', 'if row < rows as usize {', 'if row <= rows as usize {'),
    ('q8_0', 'weights read one byte late', 'w[block + 2 + lane]', 'w[block + 3 + lane]'),
    ('q8_0', 'vector read one value late', 'x[32 * g + lane]', 'x[32 * g + lane + 1]'),
    ('q8_0', 'two threads write each answer', 'if lane == 0 {', 'if lane <= 1 {'),
    ('q4_k', 'one row too many', 'if row < rows as usize {', 'if row <= rows as usize {'),
    ('q4_k', 'weights read one byte late', 'w[block + 16 + 32 * (part / 2) + lane]', 'w[block + 17 + 32 * (part / 2) + lane]'),
    ('q4_k', 'vector read one value late', 'x[256 * g + 32 * part + lane]', 'x[256 * g + 32 * part + lane + 1]'),
    ('q4_k', 'two threads write each answer', 'if lane == 0 {', 'if lane <= 1 {'),
]

source = open('src/main.rs').read()
start = {name: source.index(f'pub fn {name}(') for name in ('q8_0', 'q4_k')}
start['end'] = source.index('fn half(')
caught = 0
with tempfile.TemporaryDirectory() as tmp:
    crate = os.path.join(tmp, 'crate')
    shutil.copytree('.', crate, ignore=shutil.ignore_patterns('target', '.git'))
    env = {**os.environ, 'CARGO_TARGET_DIR': os.path.abspath('target/mistakes'), 'CARGO_TERM_COLOR': 'never'}
    for kernel, what, old, new in MISTAKES:
        a = start[kernel]
        b = start['q4_k'] if kernel == 'q8_0' else start['end']
        body = source[a:b]
        assert body.count(old) == 1, (kernel, old)
        open(os.path.join(crate, 'src/main.rs'), 'w').write(source[:a] + body.replace(old, new) + source[b:])
        run = subprocess.run(['cargo', 'oxide', 'build', '--no-fmad'], cwd=crate, env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        refused = run.returncode != 0 and 'lean proof check failed' in run.stdout
        rules = ', '.join(sorted(set(re.findall(r'`(no_oob_idx|disjoint_writes|no_data_race)` failed', run.stdout))))
        print(f'{"refused" if refused else "MISSED "}  {kernel}: {what}' + (f' ({rules})' if rules else ''), flush=True)
        if not refused:
            print(run.stdout[-2000:])
        caught += refused
print(f'{caught} of {len(MISTAKES)} mistakes refused')
sys.exit(caught != len(MISTAKES))
