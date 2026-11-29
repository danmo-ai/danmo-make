use danmo_mlx::{Error, Result};

pub struct TorchGenerator {
    state: [u32; 624],
    index: usize,
}

impl TorchGenerator {
    pub fn new(seed: i64) -> Self {
        let mut state = [0u32; 624];
        state[0] = seed as u32;
        for index in 1..624 {
            state[index] = 1_812_433_253u32
                .wrapping_mul(state[index - 1] ^ (state[index - 1] >> 30))
                .wrapping_add(index as u32);
        }
        Self { state, index: 624 }
    }

    pub fn randn(&mut self, count: usize) -> Result<Vec<f32>> {
        if count < 16 {
            return Err(Error::new(
                "MiniMax H3 Image noise",
                "torch NormalFill16 requires at least 16 values",
            ));
        }
        let mut uniforms = self.uniform24(count);
        let full = count / 16 * 16;
        box_muller16(&mut uniforms[..full]);
        let mut out = uniforms;
        if count % 16 != 0 {
            let mut tail = self.uniform24(16);
            box_muller16(&mut tail);
            out[count - 16..].copy_from_slice(&tail);
        }
        Ok(out)
    }

    fn uniform24(&mut self, count: usize) -> Vec<f32> {
        (0..count)
            .map(|_| (self.next_u32() & 0x00ff_ffff) as f32 * (1.0 / 16_777_216.0))
            .collect()
    }

    fn next_u32(&mut self) -> u32 {
        if self.index >= 624 {
            for index in 0..624 {
                let joined = (self.state[index] & 0x8000_0000)
                    | (self.state[(index + 1) % 624] & 0x7fff_ffff);
                self.state[index] = self.state[(index + 397) % 624]
                    ^ (joined >> 1)
                    ^ if joined & 1 == 1 { 2_567_483_615 } else { 0 };
            }
            self.index = 0;
        }
        let mut value = self.state[self.index];
        self.index += 1;
        value ^= value >> 11;
        value ^= (value << 7) & 2_636_928_640;
        value ^= (value << 15) & 4_022_730_752;
        value ^= value >> 18;
        value
    }
}

fn box_muller16(values: &mut [f32]) {
    for block in values.chunks_exact_mut(16) {
        for index in 0..8 {
            let u1 = 1.0 - block[index];
            let u2 = block[index + 8] as f64;
            let radius = (-2.0 * u1.ln()).sqrt();
            let theta = (2.0 * std::f64::consts::PI * u2) as f32;
            let (sin, cos) = theta.sin_cos();
            block[index] = radius * cos;
            block[index + 8] = radius * sin;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mt19937_matches_numpy_seed_sequence() {
        let mut generator = TorchGenerator::new(42);
        assert_eq!(generator.next_u32(), 1_608_637_542);
        assert_eq!(generator.next_u32(), 3_421_126_067);
        assert_eq!(generator.next_u32(), 4_083_286_876);
        let mut zero = TorchGenerator::new(0);
        assert_eq!(zero.next_u32(), 2_357_136_044);
    }

    #[test]
    fn normal_is_deterministic_and_tail_redraws_sixteen_values() {
        let mut first = TorchGenerator::new(42);
        let mut second = TorchGenerator::new(42);
        let a = first.randn(17).unwrap();
        let b = second.randn(17).unwrap();
        assert_eq!(a, b);
        assert!(a.iter().all(|value| value.is_finite()));
        let mut short = TorchGenerator::new(42);
        let prefix = short.randn(16).unwrap();
        assert_ne!(&a[..16], &prefix[..]);
        assert!(TorchGenerator::new(1).randn(15).is_err());
    }
}
