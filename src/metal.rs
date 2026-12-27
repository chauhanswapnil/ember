//! The Metal backend. The kernels are in `kernels.metal`.
//!
//! Work is recorded into command buffers, which the GPU runs in order while the
//! CPU records the next one. Within a command buffer every kernel starts after
//! the one before it has finished, so a buffer can be reused as soon as the last
//! kernel that needs it has been recorded.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::Arc;

use memmap2::Mmap;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice,
    MTLLibrary, MTLResourceOptions, MTLSize,
};

use crate::backend::{Backend, CacheShape, Precision};
use crate::error::{Error, Result, bail};
use crate::tensor::{self, Halves, Weights};

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type CommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
type Encoder = Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>;

/// Kernels assume this many lanes per SIMD-group.
const LANES: usize = 32;

/// Tensors have room for a multiple of this many rows, so that kernels can work
/// on whole blocks of tokens.
const ROW_MULTIPLE: usize = 16;

/// SIMD-groups in a threadgroup of `attend_one`, times the heads that it computes.
/// More are faster. With 128 values per head these take 28 KB of threadgroup
/// memory, and the limit is 32 KB.
const ATTENTION_SIMDGROUPS: usize = 56;

/// Metal allows 1,024 threads in a threadgroup.
const MAX_SIMDGROUPS: usize = 32;

/// The GPU gets work after this many kernels, instead of waiting for the whole
/// pass to be recorded.
const KERNELS_PER_COMMAND_BUFFER: usize = 128;

const KERNELS: [&str; 16] = [
    "linear_one_bf16",
    "linear_one_affine_f16",
    "linear_one_affine_bf16",
    "linear_batch_bf16",
    "linear_batch_affine_f16",
    "linear_batch_affine_bf16",
    "add",
    "silu_gate",
    "rms_norm",
    "prepare_heads",
    "store_cache_half",
    "store_cache_float",
    "attend_one_half",
    "attend_one_float",
    "attend_batch_half",
    "attend_batch_float",
];

pub struct Metal {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipelines: HashMap<&'static str, Pipeline>,
    /// Mapped files that the GPU can read, with the buffer that covers each.
    files: RefCell<Vec<(Arc<Mmap>, Buffer)>>,
    pool: Rc<Pool>,
    work: RefCell<Work>,
    profile: Option<RefCell<Profile>>,
}

/// How often each kernel ran, and its time on the GPU in seconds.
pub type Profile = BTreeMap<&'static str, (usize, f64)>;

#[derive(Default)]
struct Work {
    recording: Option<(CommandBuffer, Encoder)>,
    kernels: usize,
    running: Vec<CommandBuffer>,
}

/// Buffers that nothing uses any more, by size. Sizes are powers of two, so that
/// there are few of them.
#[derive(Default)]
struct Pool(RefCell<HashMap<usize, Vec<Buffer>>>);

/// Rows of f32, with one row per token.
pub struct Tensor {
    buffer: Buffer,
    /// In bytes.
    offset: usize,
    rows: usize,
    cols: usize,
    /// Where the buffer goes when the tensor is dropped. `None` for buffers that
    /// the CPU writes: it must not do so while earlier work may still be running.
    pool: Option<Rc<Pool>>,
}

impl Drop for Tensor {
    fn drop(&mut self) {
        if let Some(pool) = &self.pool {
            let mut pool = pool.0.borrow_mut();
            let free = pool.entry(self.buffer.length()).or_default();
            free.push(self.buffer.clone());
        }
    }
}

pub struct Matrix {
    rows: usize,
    cols: usize,
    group: usize,
    /// Codes, scales and biases; bf16 weights have only the first.
    buffers: [(Buffer, usize); 3],
    kernels: Kernels,
}

/// The kernels for one kind of weights.
#[derive(Clone, Copy)]
struct Kernels {
    one: &'static str,
    batch: &'static str,
}

pub struct Vector {
    buffer: Buffer,
    len: usize,
}

pub struct LayerCache {
    shape: CacheShape,
    keys: Buffer,
    values: Buffer,
    precision: Precision,
}

// These mirror the structs of the same names in `kernels.metal`.

#[repr(C)]
struct MatrixSize {
    rows: u32,
    cols: u32,
    group: u32,
    tokens: u32,
}

#[repr(C)]
struct NormParams {
    dim: u32,
    eps: f32,
}

#[repr(C)]
struct AttentionParams {
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    capacity: u32,
    first_position: u32,
    tokens: u32,
}

/// A kernel with its arguments, ready to be recorded.
struct Dispatch<'a, P> {
    kernel: &'static str,
    /// Goes to buffer 0, and `buffers` follow it.
    params: Option<&'a P>,
    /// With offsets in bytes.
    buffers: &'a [(&'a Buffer, usize)],
    /// Bytes of threadgroup memory for each index.
    scratch: &'a [usize],
    grid: Grid,
}

enum Grid {
    /// Threadgroups in each dimension, and SIMD-groups in each threadgroup.
    Groups([usize; 3], usize),
    /// One independent thread for every point.
    Threads([usize; 3]),
}

impl Metal {
    pub fn new() -> Result<Self> {
        Self::with_profile(None)
    }

    /// Runs one kernel at a time to measure each, which is slower overall.
    pub fn profiled() -> Result<Self> {
        Self::with_profile(Some(RefCell::default()))
    }

    fn with_profile(profile: Option<RefCell<Profile>>) -> Result<Self> {
        let device =
            MTLCreateSystemDefaultDevice().ok_or_else(|| Error::new("there is no Metal device"))?;
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| Error::new("cannot create a Metal command queue"))?;
        let source = NSString::from_str(include_str!("kernels.metal"));
        let library = device
            .newLibraryWithSource_options_error(&source, None)
            .map_err(|e| Error::new(format!("cannot compile the Metal kernels: {e}")))?;
        let mut pipelines = HashMap::new();
        for name in KERNELS {
            let pipeline = library
                .newFunctionWithName(&NSString::from_str(name))
                .ok_or_else(|| Error::new(format!("there is no Metal kernel {name}")))
                .and_then(|function| {
                    device
                        .newComputePipelineStateWithFunction_error(&function)
                        .map_err(|e| Error::new(format!("cannot prepare {name}: {e}")))
                })?;
            if pipeline.threadExecutionWidth() != LANES {
                bail!("{name} needs a GPU with {LANES} lanes per SIMD-group");
            }
            pipelines.insert(name, pipeline);
        }
        Ok(Metal {
            device,
            queue,
            pipelines,
            files: RefCell::default(),
            pool: Rc::default(),
            work: RefCell::default(),
            profile,
        })
    }

    /// Takes what was measured so far. Empty unless made by [`Metal::profiled`].
    pub fn take_profile(&self) -> Profile {
        match &self.profile {
            Some(profile) => profile.take(),
            None => Profile::new(),
        }
    }

    fn new_buffer(&self, bytes: usize) -> Result<Buffer> {
        self.device
            .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| Error::new(format!("cannot allocate {bytes} bytes for the GPU")))
    }

    fn buffer_with(&self, values: &[f32]) -> Result<Buffer> {
        let buffer = self.new_buffer(size_of_val(values))?;
        write(&buffer, values);
        Ok(buffer)
    }

    /// A tensor for a kernel to write.
    fn new_tensor(&self, rows: usize, cols: usize) -> Result<Tensor> {
        let bytes = padded_bytes(rows, cols).next_power_of_two();
        let free = self.pool.0.borrow_mut().get_mut(&bytes).and_then(Vec::pop);
        Ok(Tensor {
            buffer: match free {
                Some(buffer) => buffer,
                None => self.new_buffer(bytes)?,
            },
            offset: 0,
            rows,
            cols,
            pool: Some(self.pool.clone()),
        })
    }

    /// The buffer and offset for part of a mapped file. The GPU reads the file's
    /// own pages.
    fn mapped<T: tensor::Plain>(&self, values: &tensor::Mapped<T>) -> Result<(Buffer, usize)> {
        let (file, offset) = values.location();
        if !offset.is_multiple_of(4) {
            bail!("the GPU needs weights at a multiple of 4 bytes, not at {offset}");
        }
        let mut files = self.files.borrow_mut();
        if let Some((_, buffer)) = files.iter().find(|(f, _)| Arc::ptr_eq(f, file)) {
            return Ok((buffer.clone(), offset));
        }
        // SAFETY: sysconf only reads a constant.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let start = NonNull::from(&file[..]).cast::<c_void>();
        // SAFETY: the mapping starts at a page boundary and, like every mapping,
        // extends to the end of its last page. `files` keeps it alive for as long
        // as the backend, and `Drop` waits for the work that reads it. No kernel
        // writes to weights.
        let buffer = unsafe {
            self.device
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    start,
                    file.len().next_multiple_of(page),
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
        };
        let buffer = buffer.ok_or_else(|| {
            Error::new(format!(
                "cannot share {} bytes of weights with the GPU",
                file.len()
            ))
        })?;
        files.push((file.clone(), buffer.clone()));
        Ok((buffer, offset))
    }

    fn halves(&self, values: &Halves) -> Result<(Buffer, usize)> {
        match values {
            Halves::F16(values) => self.mapped(values),
            Halves::Bf16(values) => self.mapped(values),
        }
    }

    fn record<P>(&self, dispatch: Dispatch<P>) -> Result<()> {
        autoreleasepool(|_| {
            let mut work = self.work.borrow_mut();
            let encoder = match &work.recording {
                Some((_, encoder)) => encoder.clone(),
                None => {
                    let commands = self
                        .queue
                        .commandBuffer()
                        .ok_or_else(|| Error::new("cannot create a Metal command buffer"))?;
                    let encoder = commands
                        .computeCommandEncoder()
                        .ok_or_else(|| Error::new("cannot create a Metal command encoder"))?;
                    work.recording = Some((commands, encoder.clone()));
                    encoder
                }
            };
            // Metal only checks this when its validation layer is on.
            assert!(
                dispatch.scratch.iter().sum::<usize>() <= self.device.maxThreadgroupMemoryLength(),
                "{} asks for too much threadgroup memory",
                dispatch.kernel
            );
            encode(&encoder, &self.pipelines[dispatch.kernel], &dispatch);
            work.kernels += 1;
            if work.kernels == KERNELS_PER_COMMAND_BUFFER {
                work.submit();
            }
            if let Some(profile) = &self.profile {
                let seconds = work.finish()?;
                let mut profile = profile.borrow_mut();
                let entry = profile.entry(dispatch.kernel).or_default();
                entry.0 += 1;
                entry.1 += seconds;
            }
            Ok(())
        })
    }
}

impl Drop for Metal {
    fn drop(&mut self) {
        // Metal insists that every encoder is ended, and `files` must outlive the
        // work. An error has nowhere to go from here.
        let _ = self.work.borrow_mut().finish();
    }
}

impl Work {
    /// Hands what has been recorded to the GPU.
    fn submit(&mut self) {
        if let Some((commands, encoder)) = self.recording.take() {
            encoder.endEncoding();
            commands.commit();
            self.running.push(commands);
        }
        self.kernels = 0;
    }

    /// Waits until the GPU has done everything, and returns how long it took.
    fn finish(&mut self) -> Result<f64> {
        self.submit();
        // Even if one fails, the others must not outlive this call: they may still
        // be reading buffers or weights.
        for commands in &self.running {
            commands.waitUntilCompleted();
        }
        let mut seconds = 0.0;
        for commands in self.running.drain(..) {
            if commands.status() != MTLCommandBufferStatus::Completed {
                match commands.error() {
                    Some(error) => bail!("the GPU failed: {error}"),
                    None => bail!("the GPU failed without giving a reason"),
                }
            }
            seconds += commands.GPUEndTime() - commands.GPUStartTime();
        }
        Ok(seconds)
    }
}

fn encode<P>(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    dispatch: &Dispatch<P>,
) {
    let size = |[width, height, depth]: [usize; 3]| MTLSize {
        width,
        height,
        depth,
    };
    encoder.setComputePipelineState(pipeline);
    // SAFETY: each call site passes the arguments that its kernel declares, with
    // buffers large enough for the grid. Metal copies the parameters.
    unsafe {
        let mut index = 0;
        if let Some(params) = dispatch.params {
            encoder.setBytes_length_atIndex(NonNull::from(params).cast(), size_of::<P>(), 0);
            index = 1;
        }
        for (i, (buffer, offset)) in dispatch.buffers.iter().enumerate() {
            encoder.setBuffer_offset_atIndex(Some(buffer), *offset, index + i);
        }
        for (i, bytes) in dispatch.scratch.iter().enumerate() {
            encoder.setThreadgroupMemoryLength_atIndex(*bytes, i);
        }
    }
    match dispatch.grid {
        Grid::Groups(groups, simdgroups) => {
            let threads = simdgroups * LANES;
            assert!(threads <= pipeline.maxTotalThreadsPerThreadgroup());
            encoder.dispatchThreadgroups_threadsPerThreadgroup(size(groups), size([threads, 1, 1]));
        }
        Grid::Threads(threads) => {
            encoder.dispatchThreads_threadsPerThreadgroup(
                size(threads),
                size([threads[0].min(8 * LANES), 1, 1]),
            );
        }
    }
}

fn padded_bytes(rows: usize, cols: usize) -> usize {
    rows.next_multiple_of(ROW_MULTIPLE) * cols * size_of::<f32>()
}

/// Copies values to the start of a buffer that no kernel is using.
fn write(buffer: &Buffer, values: &[f32]) {
    assert!(size_of_val(values) <= buffer.length());
    // SAFETY: the buffer is in shared memory, has room for the values, and
    // cannot overlap them because Metal allocated it.
    unsafe {
        let to = buffer.contents().cast::<f32>().as_ptr();
        std::ptr::copy_nonoverlapping(values.as_ptr(), to, values.len());
    }
}

/// Attention reads whole blocks of 32 positions.
fn whole_blocks(shape: CacheShape) -> CacheShape {
    CacheShape {
        capacity: shape.capacity.next_multiple_of(32),
        ..shape
    }
}

/// Bytes for each number in the cache.
fn value_bytes(precision: Precision) -> usize {
    match precision {
        Precision::Half => 2,
        Precision::Full => 4,
    }
}

/// Copies the first `filled` positions of every head to a buffer with another
/// capacity. No kernel may be using either buffer.
fn copy_heads(
    from: &Buffer,
    from_shape: CacheShape,
    to: &Buffer,
    to_shape: CacheShape,
    filled: usize,
    value_bytes: usize,
) {
    assert!(filled <= from_shape.capacity && filled <= to_shape.capacity);
    assert!(from_shape.values() * value_bytes <= from.length());
    assert!(to_shape.values() * value_bytes <= to.length());
    let row = from_shape.head_dim * value_bytes;
    for head in 0..from_shape.kv_heads {
        // SAFETY: both buffers are in shared memory and hold their whole shape, as
        // checked above, so each head's first `filled` rows are inside them. They
        // are separate allocations, so they do not overlap.
        unsafe {
            let from = from.contents().cast::<u8>().as_ptr();
            let to = to.contents().cast::<u8>().as_ptr();
            std::ptr::copy_nonoverlapping(
                from.add(head * from_shape.capacity * row),
                to.add(head * to_shape.capacity * row),
                filled * row,
            );
        }
    }
}

impl Backend for Metal {
    const BATCH: usize = 512;
    const EXACT: bool = false;

    type Tensor = Tensor;
    type Matrix = Matrix;
    type Vector = Vector;
    type LayerCache = LayerCache;

    fn matrix(&self, matrix: tensor::Matrix) -> Result<Matrix> {
        let (rows, cols) = (matrix.rows(), matrix.cols());
        if !cols.is_multiple_of(32) {
            bail!("the Metal backend needs matrices with a multiple of 32 columns, not {cols}");
        }
        let (group, buffers, kernels) = match matrix.weights() {
            Weights::Bf16(weights) => {
                let weights = self.mapped(weights)?;
                let kernels = Kernels {
                    one: "linear_one_bf16",
                    batch: "linear_batch_bf16",
                };
                (0, [weights.clone(), weights.clone(), weights], kernels)
            }
            Weights::Affine(affine) => {
                if !affine.group.is_multiple_of(16) {
                    bail!("the Metal backend needs groups of a multiple of 16 weights");
                }
                let kernels = match (&affine.scales, &affine.biases) {
                    (Halves::F16(_), Halves::F16(_)) => Kernels {
                        one: "linear_one_affine_f16",
                        batch: "linear_batch_affine_f16",
                    },
                    (Halves::Bf16(_), Halves::Bf16(_)) => Kernels {
                        one: "linear_one_affine_bf16",
                        batch: "linear_batch_affine_bf16",
                    },
                    _ => bail!("scales and biases have different types"),
                };
                let buffers = [
                    self.mapped(&affine.codes)?,
                    self.halves(&affine.scales)?,
                    self.halves(&affine.biases)?,
                ];
                (affine.group, buffers, kernels)
            }
        };
        Ok(Matrix {
            rows,
            cols,
            group,
            buffers,
            kernels,
        })
    }

    fn vector(&self, values: Vec<f32>) -> Result<Vector> {
        if !values.len().is_multiple_of(8) {
            bail!(
                "the Metal backend needs vectors of a multiple of 8 values, not {}",
                values.len()
            );
        }
        Ok(Vector {
            buffer: self.buffer_with(&values)?,
            len: values.len(),
        })
    }

    fn layer_cache(&self, shape: CacheShape, precision: Precision) -> Result<LayerCache> {
        if shape.head_dim > 128 {
            bail!(
                "the Metal backend supports up to 128 values per head, not {}",
                shape.head_dim
            );
        }
        let shape = whole_blocks(shape);
        let bytes = shape.values() * value_bytes(precision);
        Ok(LayerCache {
            shape,
            keys: self.new_buffer(bytes)?,
            values: self.new_buffer(bytes)?,
            precision,
        })
    }

    /// Metal cannot extend a buffer, so this copies into new ones. For a moment,
    /// one layer takes the old and the new memory.
    fn grow_cache(&self, cache: &mut LayerCache, capacity: usize, filled: usize) -> Result<()> {
        if capacity <= cache.shape.capacity {
            return Ok(());
        }
        // Kernels that are still running may write to the old buffers.
        autoreleasepool(|_| self.work.borrow_mut().finish())?;
        let to = whole_blocks(CacheShape {
            capacity,
            ..cache.shape
        });
        let value = value_bytes(cache.precision);
        let keys = self.new_buffer(to.values() * value)?;
        let values = self.new_buffer(to.values() * value)?;
        copy_heads(&cache.keys, cache.shape, &keys, to, filled, value);
        copy_heads(&cache.values, cache.shape, &values, to, filled, value);
        (cache.keys, cache.values, cache.shape) = (keys, values, to);
        Ok(())
    }

    fn tensor(&self, values: Vec<f32>, cols: usize) -> Result<Tensor> {
        let rows = values.len() / cols;
        let buffer = self.new_buffer(padded_bytes(rows, cols))?;
        write(&buffer, &values);
        Ok(Tensor {
            buffer,
            offset: 0,
            rows,
            cols,
            pool: None,
        })
    }

    fn read(&self, tensor: &Tensor) -> Result<Vec<f32>> {
        autoreleasepool(|_| self.work.borrow_mut().finish())?;
        let len = tensor.rows * tensor.cols;
        assert!(tensor.offset + len * size_of::<f32>() <= tensor.buffer.length());
        // SAFETY: the values are inside the buffer, which is in shared memory, and
        // the GPU has finished writing them.
        Ok(unsafe {
            let from = tensor.buffer.contents().cast::<u8>().add(tensor.offset);
            std::slice::from_raw_parts(from.cast::<f32>().as_ptr(), len).to_vec()
        })
    }

    fn last_row(&self, mut tensor: Tensor, cols: usize) -> Tensor {
        assert_eq!(tensor.cols, cols);
        tensor.offset += (tensor.rows - 1) * cols * size_of::<f32>();
        tensor.rows = 1;
        tensor
    }

    fn linear(&self, weights: &Matrix, x: &Tensor) -> Result<Tensor> {
        assert_eq!(x.cols, weights.cols);
        let out = self.new_tensor(x.rows, weights.rows)?;
        let [codes, scales, biases] = &weights.buffers;
        let (kernel, scratch, grid) = match x.rows {
            1 => {
                let groups = [weights.rows.div_ceil(8), 1, 1];
                (weights.kernels.one, &[][..], Grid::Groups(groups, 2))
            }
            tokens => {
                let groups = [weights.rows.div_ceil(64), tokens.div_ceil(32), 1];
                let expanded = 64 * 32 * size_of::<f32>();
                let inputs = 32 * 32 * size_of::<f32>();
                let grid = Grid::Groups(groups, 4);
                (weights.kernels.batch, &[expanded, inputs][..], grid)
            }
        };
        self.record(Dispatch {
            kernel,
            params: Some(&MatrixSize {
                rows: weights.rows as u32,
                cols: weights.cols as u32,
                group: weights.group as u32,
                tokens: x.rows as u32,
            }),
            buffers: &[
                (&codes.0, codes.1),
                (&scales.0, scales.1),
                (&biases.0, biases.1),
                (&x.buffer, x.offset),
                (&out.buffer, out.offset),
            ],
            scratch,
            grid,
        })?;
        Ok(out)
    }

    fn rms_norm(&self, x: &Tensor, weight: &Vector, eps: f32) -> Result<Tensor> {
        assert_eq!(x.cols, weight.len);
        let out = self.new_tensor(x.rows, x.cols)?;
        self.record(Dispatch {
            kernel: "rms_norm",
            params: Some(&NormParams {
                dim: weight.len as u32,
                eps,
            }),
            buffers: &[
                (&x.buffer, x.offset),
                (&weight.buffer, 0),
                (&out.buffer, out.offset),
            ],
            scratch: &[],
            grid: Grid::Groups([x.rows, 1, 1], 1),
        })?;
        Ok(out)
    }

    fn prepare_heads(
        &self,
        x: Tensor,
        weight: &Vector,
        eps: f32,
        rotation: &Tensor,
    ) -> Result<Tensor> {
        assert_eq!((rotation.rows, rotation.cols), (x.rows, weight.len));
        self.record(Dispatch {
            kernel: "prepare_heads",
            params: Some(&NormParams {
                dim: weight.len as u32,
                eps,
            }),
            buffers: &[
                (&x.buffer, x.offset),
                (&weight.buffer, 0),
                (&rotation.buffer, rotation.offset),
            ],
            scratch: &[],
            grid: Grid::Groups([x.cols / weight.len, x.rows, 1], 1),
        })?;
        Ok(x)
    }

    fn attention(
        &self,
        queries: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        cache: &mut LayerCache,
        first_position: usize,
    ) -> Result<Tensor> {
        let CacheShape {
            kv_heads,
            head_dim,
            capacity,
        } = cache.shape;
        let (tokens, heads) = (queries.rows, queries.cols / head_dim);
        if heads > 4 * kv_heads {
            bail!("the Metal backend supports up to 4 heads per key-value head");
        }
        assert!(first_position + tokens <= capacity);
        assert_eq!((keys.rows, keys.cols), (tokens, kv_heads * head_dim));
        assert_eq!((values.rows, values.cols), (tokens, kv_heads * head_dim));
        let [store, one, batch] = match cache.precision {
            Precision::Half => ["store_cache_half", "attend_one_half", "attend_batch_half"],
            Precision::Full => [
                "store_cache_float",
                "attend_one_float",
                "attend_batch_float",
            ],
        };
        let params = AttentionParams {
            heads: heads as u32,
            kv_heads: kv_heads as u32,
            head_dim: head_dim as u32,
            capacity: capacity as u32,
            first_position: first_position as u32,
            tokens: tokens as u32,
        };
        self.record(Dispatch {
            kernel: store,
            params: Some(&params),
            buffers: &[
                (&keys.buffer, keys.offset),
                (&values.buffer, values.offset),
                (&cache.keys, 0),
                (&cache.values, 0),
            ],
            scratch: &[],
            grid: Grid::Threads([head_dim / 4, kv_heads, tokens]),
        })?;

        let out = self.new_tensor(tokens, queries.cols)?;
        let head_bytes = head_dim * size_of::<f32>();
        let (kernel, scratch, grid) = if tokens == 1 {
            let sharing = heads / kv_heads;
            let simdgroups = (ATTENTION_SIMDGROUPS / sharing).min(MAX_SIMDGROUPS);
            let scratch = [
                simdgroups * sharing * head_bytes,
                simdgroups * size_of::<[[f32; 4]; 2]>(),
            ];
            (one, scratch, Grid::Groups([kv_heads, 1, 1], simdgroups))
        } else {
            // 32 keys or values. For each token, its scores for them, the highest
            // score and the total weight.
            let scratch = [32 * head_bytes, 64 * (32 + 2) * size_of::<f32>()];
            let groups = [heads, tokens.div_ceil(64), 1];
            (batch, scratch, Grid::Groups(groups, 4))
        };
        self.record(Dispatch {
            kernel,
            params: Some(&params),
            buffers: &[
                (&queries.buffer, queries.offset),
                (&cache.keys, 0),
                (&cache.values, 0),
                (&out.buffer, out.offset),
            ],
            scratch: &scratch,
            grid,
        })?;
        Ok(out)
    }

    fn silu_gate(&self, gate: Tensor, up: &Tensor) -> Result<Tensor> {
        self.elementwise("silu_gate", gate, up)
    }

    fn add(&self, x: Tensor, y: &Tensor) -> Result<Tensor> {
        self.elementwise("add", x, y)
    }
}

impl Metal {
    /// Runs a kernel on each pair of values and returns the result in a new
    /// tensor: `x` may be one that the CPU wrote.
    fn elementwise(&self, kernel: &'static str, x: Tensor, y: &Tensor) -> Result<Tensor> {
        assert_eq!((x.rows, x.cols), (y.rows, y.cols));
        let out = self.new_tensor(x.rows, x.cols)?;
        self.record(Dispatch::<()> {
            kernel,
            params: None,
            buffers: &[
                (&x.buffer, x.offset),
                (&y.buffer, y.offset),
                (&out.buffer, out.offset),
            ],
            scratch: &[],
            grid: Grid::Threads([(x.rows * x.cols).div_ceil(4), 1, 1]),
        })?;
        Ok(out)
    }
}
