# Proved kernels

[![proofs](https://github.com/draconitic-labs/proved-kernels/actions/workflows/proofs.yml/badge.svg)](https://github.com/draconitic-labs/proved-kernels/actions/workflows/proofs.yml)

Two GPU kernels in Rust that multiply a quantized GGUF matrix by a vector, one for the Q8_0 format and one for Q4_K. When the project compiles, Lean 4 has to prove that each kernel never reads or writes outside its buffers and that no two threads write to the same place, for a matrix of any size. If a proof fails, so does the build.

They are ports of the CUDA C++ kernels in [Frost](https://github.com/draconitic-labs/frost), an inference engine, and they give the same bytes as the originals.

| | Rows compared | Original on an RTX 5060 Ti | Original on a BC-160 (AMD) |
| --- | ---: | --- | --- |
| Q8_0 | 3,069 | same bytes | same bytes |
| Q4_K | 3,069 | same bytes | same bytes |

The Rust kernels ran on the RTX 5060 Ti. The inputs are random, with zero, subnormal and very large scales mixed in. One of the two matrices for each format has padding between its rows.

## What the proof covers

The compiler is NVIDIA's [cuda-oxide](https://github.com/NVIDIA/cuda-rust), whose `verify` attribute is a preview. The contract says what the caller must provide, and it's checked before each launch. `verify` names what Lean has to prove from it.

```rust
#[launch_contract(domain = 1, block = (256, 1, 1), requires = (
    stride >= 34 * groups,
    w.len() >= rows * stride,
    x.len() >= 32 * groups,
    y.len() >= rows,
))]
#[verify(no_oob_idx(w, x, y), disjoint_writes(y))]
#[kernel]
pub fn q8_0(w: &[u8], x: &[f32], y: &mut [f32], groups: u32, stride: u32, rows: u32) {
```

Three things are outside the proof:

- **The numbers.** Lean checks where the kernel reads and writes, and nothing about the arithmetic. That's why the bytes are compared as well.
- **Whether every row gets an answer.** cuda-oxide's check for this, `writes_all_elems`, assumes at least one launched thread for each element. Here one thread in every 32 writes a row, so the check doesn't apply, and a launch with too few blocks would leave rows out. The program launches one block for every eight rows.
- **The tools underneath.** The proof trusts the Rust compiler, cuda-oxide's translation into Lean, and the steps from there to machine code.

## Mistakes it catches

[`tests/mistakes.py`](tests/mistakes.py) plants eight mistakes, one at a time, and Lean refuses all of them. Four are in each kernel: one row too many, weights read one byte late, the vector read one value late, and two threads writing each answer. The [proofs workflow](.github/workflows/proofs.yml) runs that test and the real proofs on every push, through [prove-cuda-kernels](https://github.com/draconitic-labs/prove-cuda-kernels).

## Run it

You need Linux, an NVIDIA card with driver 580 or later, and cuda-oxide's [prerequisites](https://nvidia.github.io/cuda-rust/cuda-oxide/getting-started/installation.html), including Lean 4. The first build also builds cuda-oxide itself, and took 9 minutes here with four build jobs.

```bash
cargo +1.99.1 install --git https://github.com/NVIDIA/cuda-rust.git --rev 8a1eb30c57 cargo-oxide
git clone https://github.com/draconitic-labs/proved-kernels
cd proved-kernels
cargo oxide build --no-fmad
```

The build prints what it proved for each kernel:

```text
[lean-verifier] Verified kernel `q8_0` (1D block = 256x1x1):
  requires:      param[4] >= 34 * param[3], param[0].len() >= param[5] * param[4], param[1].len() >= 32 * param[3], param[2].len() >= param[5]
  proved:        no_oob_idx(param 0, param 1, param 2) -> CudaOxide.Contracts.Program.MirNoOobGlobal
  proved:        disjoint_writes(param 2) -> CudaOxide.Contracts.Program.MirDisjointWrites
  bounds elided: 5 proven `mir.assert` check(s) removed before PTX lowering
```

The last line means that Rust's own bounds checks were taken out of the GPU code, since the proof makes them unnecessary. `--no-fmad` keeps the compiler from merging a multiplication and an addition into one rounding, which would change the last bits.

To compare with the original kernels, get Frost and run the script. It needs Python and `libnvrtc.so.13` from the CUDA toolkit. If the library isn't on the loader's path, set `NVRTC` to its full path.

```bash
git clone --branch v0.1.0 https://github.com/draconitic-labs/frost ../frost
compare/all.sh ../frost
```

Add `amd` at the end to run the originals on an AMD card too, with HIP installed. `AMD_ARCH` is the compiler's name for your chip, `gfx1011` unless you set it.

## Writing a kernel the prover accepts

- Put the relation between a buffer's length and its shape in the contract, as in `w.len() >= rows * stride`. The proof has nothing else to go on.
- Guard the row with `if row < rows { ... }`. The same kernel with `if row >= rows { return; }` first was refused, because `row` comes from a division ([issue 2030](https://github.com/NVIDIA/cuda-rust/issues/2030)).
- Keep an index as sums and products of the sizes in the contract. The Q4_K kernel reads each block's scales from three places depending on the part of the block, and that needed no extra help.

[Apache License 2.0](LICENSE)
