//! GGUF matrix rows times a vector on an NVIDIA GPU, with bounds and races ruled out by proof.
#![feature(f16)]
use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use cuda_device::{cuda_module, kernel, launch_contract, thread, verify, warp};

/// One warp of 32 threads computes each row, and each block of 256 threads computes 8 rows.
#[cuda_module]
mod kernels {
    use super::*;

    /// Q8_0. A row is `groups` blocks of 34 bytes: a half-precision scale, then 32 signed bytes.
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            stride >= 34 * groups,
            w.len() >= rows * stride,
            x.len() >= 32 * groups,
            y.len() >= rows,
        ),
    )]
    #[verify(no_oob_idx(w, x, y), disjoint_writes(y))]
    #[kernel]
    pub fn q8_0(w: &[u8], x: &[f32], y: &mut [f32], groups: u32, stride: u32, rows: u32) {
        let thread = thread::index_1d().get();
        let row = thread / 32;
        let lane = thread % 32;
        if row < rows as usize {
            let base = row * stride as usize;
            let mut sum = 0.0f32;
            let mut g = 0usize;
            while g < groups as usize {
                let block = base + 34 * g;
                let scale = f16::from_bits(w[block] as u16 | ((w[block + 1] as u16) << 8)) as f32;
                let weight = scale * (w[block + 2 + lane] as i8 as f32);
                sum = weight.mul_add(x[32 * g + lane], sum);
                g += 1;
            }
            sum += warp::shuffle_xor_f32(sum, 8);
            sum += warp::shuffle_xor_f32(sum, 16);
            let mut total = -0.0f32;
            let mut j = 0u32;
            while j < 8 {
                total += warp::shuffle_f32(sum, j);
                j += 1;
            }
            if lane == 0 {
                y[row] = total;
            }
        }
    }

    /// Q4_K. A row is `groups` blocks of 144 bytes: a half-precision scale and minimum, eight
    /// 6-bit scales and eight 6-bit minimums packed in 12 bytes, then 256 weights of 4 bits.
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            stride >= 144 * groups,
            w.len() >= rows * stride,
            x.len() >= 256 * groups,
            y.len() >= rows,
        ),
    )]
    #[verify(no_oob_idx(w, x, y), disjoint_writes(y))]
    #[kernel]
    pub fn q4_k(w: &[u8], x: &[f32], y: &mut [f32], groups: u32, stride: u32, rows: u32) {
        let thread = thread::index_1d().get();
        let row = thread / 32;
        let lane = thread % 32;
        if row < rows as usize {
            let base = row * stride as usize;
            let mut sum = 0.0f32;
            let mut g = 0usize;
            while g < groups as usize {
                let block = base + 144 * g;
                let scale = f16::from_bits(w[block] as u16 | ((w[block + 1] as u16) << 8)) as f32;
                let min = f16::from_bits(w[block + 2] as u16 | ((w[block + 3] as u16) << 8)) as f32;
                let mut part = 0usize;
                while part < 8 {
                    // Parts 0 to 3 use the low six bits. Parts 4 to 7 are split between
                    // the four bytes at the end and the top two bits of the first eight.
                    let quarter = part % 4;
                    let first = w[block + 4 + quarter] as u32;
                    let second = w[block + 8 + quarter] as u32;
                    let third = w[block + 12 + quarter] as u32;
                    let (scale_part, min_part) = if part < 4 {
                        (first & 63, second & 63)
                    } else {
                        ((third & 15) | ((first >> 6) << 4), (third >> 4) | ((second >> 6) << 4))
                    };
                    let pair = w[block + 16 + 32 * (part / 2) + lane] as u32;
                    let q = if part % 2 == 0 { pair & 15 } else { pair >> 4 };
                    let weight = scale * (scale_part as f32) * (q as f32) - min * (min_part as f32);
                    sum = weight.mul_add(x[256 * g + 32 * part + lane], sum);
                    part += 1;
                }
                g += 1;
            }
            sum += warp::shuffle_xor_f32(sum, 8);
            sum += warp::shuffle_xor_f32(sum, 16);
            let mut total = -0.0f32;
            let mut j = 0u32;
            while j < 8 {
                total += warp::shuffle_f32(sum, j);
                j += 1;
            }
            if lane == 0 {
                y[row] = total;
            }
        }
    }
}

fn half(b: &[u8]) -> f32 {
    f16::from_le_bytes([b[0], b[1]]) as f32
}

/// The same row on the processor, with the same rounding and the same order of additions.
fn reference(q4: bool, w: &[u8], x: &[f32], groups: usize) -> f32 {
    let mut s = [0f32; 32];
    let block_len = if q4 { 144 } else { 34 };
    for (g, b) in w.chunks_exact(block_len).take(groups).enumerate() {
        for part in 0..if q4 { 8 } else { 1 } {
            for lane in 0..32 {
                let (weight, at) = if q4 {
                    let k = part % 4;
                    let (scale, min) = if part < 4 {
                        (b[4 + k] & 63, b[8 + k] & 63)
                    } else {
                        (b[12 + k] & 15 | b[4 + k] >> 6 << 4, b[12 + k] >> 4 | b[8 + k] >> 6 << 4)
                    };
                    let q = b[16 + 32 * (part / 2) + lane] >> (4 * (part % 2)) & 15;
                    (half(b) * scale as f32 * q as f32 - half(&b[2..]) * min as f32, 256 * g + 32 * part + lane)
                } else {
                    (half(b) * (b[2 + lane] as i8 as f32), 32 * g + lane)
                };
                s[lane] = weight.mul_add(x[at], s[lane]);
            }
        }
    }
    for step in [8, 16] {
        let old = s;
        for lane in 0..32 {
            s[lane] = old[lane] + old[lane ^ step];
        }
    }
    s[..8].iter().fold(-0.0, |total, v| total + v)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (format, input, output, passes) = match args.as_slice() {
        [format, input, output] => (format, input, output, 0),
        [format, input, output, passes] => (format, input, output, passes.parse()?),
        _ => return Err("usage: proved-kernels q8_0|q4_k INPUT OUTPUT [TIMED_PASSES]".into()),
    };
    let q4 = match format.as_str() {
        "q8_0" => false,
        "q4_k" => true,
        other => return Err(format!("{other} is not q8_0 or q4_k").into()),
    };
    // The input is groups, stride and rows as u32, then the weights, then the vector.
    let bytes = std::fs::read(input)?;
    let word = |i: usize| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap());
    let (groups, stride, rows) = (word(0), word(1), word(2));
    let (w, x) = bytes[12..].split_at(rows as usize * stride as usize);
    let x: Vec<f32> = x.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();

    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let w_dev = DeviceBuffer::from_host(&stream, w)?;
    let x_dev = DeviceBuffer::from_host(&stream, &x)?;
    let mut y_dev = DeviceBuffer::<f32>::zeroed(&stream, rows as usize)?;
    // SAFETY: the program embeds one module, built from `kernels` above.
    let module = unsafe { kernels::load(&ctx)? };
    let grid = LaunchConfig1D::new(rows.div_ceil(8), 256, 0);
    let mut run = || -> Result<f64, Box<dyn std::error::Error>> {
        let start = std::time::Instant::now();
        if q4 {
            let launch = module.prepare_q4_k(grid)?;
            module.q4_k(&stream, &launch, &w_dev, &x_dev, &mut y_dev, groups, stride, rows)?;
        } else {
            let launch = module.prepare_q8_0(grid)?;
            module.q8_0(&stream, &launch, &w_dev, &x_dev, &mut y_dev, groups, stride, rows)?;
        }
        stream.synchronize()?;
        Ok(w.len() as f64 / start.elapsed().as_secs_f64() / 1e9)
    };
    run()?;
    let mut speeds = (0..passes).map(|_| run()).collect::<Result<Vec<_>, _>>()?;
    if passes > 0 {
        speeds.sort_by(f64::total_cmp);
        println!("{format}: {:.1} GB/s, middle of {passes} passes", speeds[passes / 2]);
    }
    let y = y_dev.to_host_vec(&stream)?;
    std::fs::write(output, y.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;

    let different = y
        .iter()
        .zip(w.chunks_exact(stride as usize))
        .filter(|(got, row)| got.to_bits() != reference(q4, row, &x, groups as usize).to_bits())
        .count();
    println!("{format}: {rows} rows on the GPU, {different} differ from the processor");
    if different == 0 { Ok(()) } else { Err("results differ".into()) }
}
