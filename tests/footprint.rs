//! Checks that the system counts the memory that the GPU uses. Alone in its file,
//! because the footprint is that of the whole process.
#![cfg(target_os = "macos")]

use ember::backend::{Backend, CacheShape, Precision};
use ember::memory::peak_memory;
use ember::metal::Metal;

#[test]
fn the_footprint_includes_the_cache() {
    let footprint = || peak_memory().footprint.unwrap() as usize;
    let metal = Metal::new().unwrap();
    let (kv_heads, head_dim, capacity) = (8, 128, 1 << 16);
    let shape = CacheShape {
        kv_heads,
        head_dim,
        capacity: 256,
    };
    let mut cache = metal.layer_cache(shape, capacity, Precision::Half).unwrap();
    // Keys and values, at two bytes for each number.
    let bytes = 2 * 2 * kv_heads * head_dim * capacity;
    let before = footprint();
    assert!(before < bytes / 2, "{before} bytes before the cache grew");

    // Grown while empty, as for a long first prompt, so the CPU has nothing to move.
    metal.grow_cache(&mut cache, capacity, 0).unwrap();
    let cols = kv_heads * head_dim;
    let row = || metal.tensor(vec![1.0; 2 * cols], cols).unwrap();
    let first = capacity - 2;
    metal.store(&row(), &row(), &mut cache, first).unwrap();
    let out = metal.attention(&row(), kv_heads, &cache, first).unwrap();
    metal.read(&out).unwrap();

    let after = footprint();
    println!("cache {bytes}, footprint {before} before and {after} after");
    assert!(
        (bytes..bytes * 3 / 2).contains(&after),
        "{after} bytes with a cache of {bytes}"
    );
}
