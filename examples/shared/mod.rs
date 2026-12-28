//! What `trace` and `chat` both need to show how a reply came about.

/// As the engine does it to the keys and queries of a model without recurrent layers.
pub fn balance(query_norm: &mut [f32], key_norm: &mut [f32]) {
    let half = key_norm.len() / 2;
    for i in 0..half {
        let largest = key_norm[i].abs().max(key_norm[i + half].abs());
        let factor = largest.log2().round().exp2();
        if factor.is_normal() {
            for i in [i, i + half] {
                key_norm[i] /= factor;
                query_norm[i] *= factor;
            }
        }
    }
}

pub fn softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f64> = logits.iter().map(|l| f64::from(l - max).exp()).collect();
    let sum: f64 = weights.iter().sum();
    weights.iter().map(|w| w / sum).collect()
}

/// The first one if several are equal, as in [`argmax`].
pub fn likeliest(chances: &[f64], count: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..chances.len()).collect();
    let likelier = |a: &usize, b: &usize| chances[*b].total_cmp(&chances[*a]).then(a.cmp(b));
    order.select_nth_unstable_by(count, likelier);
    order.truncate(count);
    order.sort_by(likelier);
    order
}

pub fn base64(bytes: impl Iterator<Item = u8>) -> String {
    const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let bytes: Vec<u8> = bytes.collect();
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let mut group = [0; 3];
        group[..chunk.len()].copy_from_slice(chunk);
        let bits = u32::from_be_bytes([0, group[0], group[1], group[2]]);
        for i in 0..4 {
            out.push(match i <= chunk.len() {
                true => DIGITS[(bits >> (18 - 6 * i)) as usize & 63] as char,
                false => '=',
            });
        }
    }
    out
}
