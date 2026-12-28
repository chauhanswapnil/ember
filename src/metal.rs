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

use block2::RcBlock;
use memmap2::{Mmap, MmapMut, MmapRaw};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDataType,
    MTLDevice, MTLFunctionConstantValues, MTLLibrary, MTLResourceOptions, MTLSize,
};

use crate::backend::{Backend, CacheShape, DeltaShape, DeltaWeights, Precision};
use crate::error::{Error, Result, bail};
use crate::ops::{self, Stored};
use crate::tensor::{self, F16, Halves, Weights};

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
/// memory, and the limit is 32 KB. Larger heads have to do with fewer.
const ATTENTION_SIMDGROUPS: usize = 56;

/// SIMD-groups in a threadgroup of `attend_batch`. Each team of 2, or of 4 for more than
/// 128 values per head, computes 8 tokens.
const BATCH_SIMDGROUPS: usize = 8;

/// SIMD-groups in a threadgroup of `delta_rule`. Each computes one number per token.
const DELTA_SIMDGROUPS: usize = 8;

/// Metal allows 1,024 threads in a threadgroup.
const MAX_SIMDGROUPS: usize = 32;

/// The GPU gets work after this many kernels, instead of waiting for the whole
/// pass to be recorded.
const KERNELS_PER_COMMAND_BUFFER: usize = 128;

/// Names a kernel in `kernels.metal`, prepared for one size if it needs that.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Kernel {
    name: &'static str,
    head_dim: Option<usize>,
}

impl From<&'static str> for Kernel {
    fn from(name: &'static str) -> Self {
        Kernel {
            name,
            head_dim: None,
        }
    }
}

pub struct Metal {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    /// Kernels that have been prepared. Each takes memory, so only what the model
    /// uses is here.
    pipelines: RefCell<HashMap<Kernel, Pipeline>>,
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
    keys: Growing,
    values: Growing,
    precision: Precision,
}

pub struct DeltaMatrices {
    shape: DeltaShape,
    convolution: Buffer,
    /// A rate and a bias for each value head.
    decay: Buffer,
}

pub struct DeltaState {
    shape: DeltaShape,
    /// `[value_head][value_dim][key_dim]`
    memory: Buffer,
    /// Queries, keys and values of the last tokens, for the convolution.
    history: Buffer,
}

/// A buffer that can be extended without moving. It covers the start of memory
/// that is reserved for the cache's limit, whose later pages take no space until
/// the buffer reaches them.
struct Growing {
    memory: Arc<MmapRaw>,
    buffer: Buffer,
}

impl Growing {
    /// # Safety
    ///
    /// It must hold rows of `T` in this shape, and nothing may write to it meanwhile.
    unsafe fn unpack<T: Stored>(&self, shape: CacheShape, filled: usize) -> Vec<f32> {
        let len = shape.rows() * T::row_len(shape.head_dim);
        assert!(len * size_of::<T>() <= self.buffer.length());
        // SAFETY: the buffer covers that much of the mapping, which starts at a page
        // boundary. The rest is up to the caller.
        let rows = unsafe { std::slice::from_raw_parts(self.memory.as_ptr().cast::<T>(), len) };
        ops::unpack(rows, shape.capacity, filled, shape.head_dim)
    }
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
struct HeadParams {
    dim: u32,
    rotary_dim: u32,
    eps: f32,
}

#[repr(C)]
struct DeltaParams {
    key_heads: u32,
    key_dim: u32,
    value_heads: u32,
    value_dim: u32,
    window: u32,
    tokens: u32,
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
    kernel: Kernel,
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
        let metal = Metal {
            device,
            queue,
            library,
            pipelines: RefCell::default(),
            files: RefCell::default(),
            pool: Rc::default(),
            work: RefCell::default(),
            profile,
        };
        for name in [
            "add",
            "silu_gate",
            "sigmoid_gate",
            "split",
            "rms_norm",
            "prepare_heads",
        ] {
            metal.prepare(name.into())?;
        }
        Ok(metal)
    }

    /// Compiles a kernel for this GPU, unless that has been done.
    fn prepare(&self, kernel: Kernel) -> Result<()> {
        let mut pipelines = self.pipelines.borrow_mut();
        if pipelines.contains_key(&kernel) {
            return Ok(());
        }
        let Kernel { name, head_dim } = kernel;
        let ns_name = NSString::from_str(name);
        let function = match head_dim {
            None => self
                .library
                .newFunctionWithName(&ns_name)
                .ok_or_else(|| Error::new(format!("there is no Metal kernel {name}")))?,
            Some(head_dim) => {
                let constants = MTLFunctionConstantValues::new();
                let head_dim = head_dim as u32;
                // SAFETY: the value has the type that is given, and Metal copies it.
                unsafe {
                    constants.setConstantValue_type_atIndex(
                        NonNull::from(&head_dim).cast(),
                        MTLDataType::UInt,
                        0,
                    );
                }
                self.library
                    .newFunctionWithName_constantValues_error(&ns_name, &constants)
                    .map_err(|e| Error::new(format!("cannot specialise {name}: {e}")))?
            }
        };
        let pipeline = self
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| Error::new(format!("cannot prepare {name}: {e}")))?;
        if pipeline.threadExecutionWidth() != LANES {
            bail!("{name} needs a GPU with {LANES} lanes per SIMD-group");
        }
        pipelines.insert(kernel, pipeline);
        Ok(())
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

    /// A buffer of `bytes` with addresses reserved up to `most` bytes.
    fn growing(&self, bytes: usize, most: usize) -> Result<Growing> {
        let memory = MmapMut::map_anon(most.next_multiple_of(page_size()))
            .map_err(|e| Error::new(format!("cannot reserve addresses for the cache: {e}")))?;
        let memory = Arc::new(MmapRaw::from(memory));
        let buffer = self.cover(&memory, 0, bytes)?;
        Ok(Growing { memory, buffer })
    }

    /// A buffer over at least the first `bytes` of `memory`, which it keeps alive.
    /// An earlier buffer covered the first `covered` bytes.
    fn cover(&self, memory: &Arc<MmapRaw>, covered: usize, bytes: usize) -> Result<Buffer> {
        let bytes = bytes.next_multiple_of(page_size());
        assert!(bytes <= memory.len());
        touch(memory, covered, bytes);
        let start = NonNull::new(memory.as_mut_ptr()).expect("a mapping is never at address 0");
        let owner = memory.clone();
        let release = RcBlock::new(move |_: NonNull<c_void>, _: usize| {
            // Metal frees this block, and `owner` with it, once it has called it.
            let _ = &owner;
        });
        // SAFETY: the range starts at a page boundary, is a whole number of pages
        // inside the mapping, and stays mapped for as long as the buffer exists.
        let buffer = unsafe {
            self.device
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    start.cast(),
                    bytes,
                    MTLResourceOptions::StorageModeShared,
                    Some(&release),
                )
        };
        buffer
            .ok_or_else(|| Error::new(format!("cannot share {bytes} bytes of cache with the GPU")))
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
        let start = NonNull::from(&file[..]).cast::<c_void>();
        // SAFETY: the mapping starts at a page boundary and, like every mapping,
        // extends to the end of its last page. `files` keeps it alive for as long
        // as the backend, and `Drop` waits for the work that reads it. No kernel
        // writes to weights.
        let buffer = unsafe {
            self.device
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    start,
                    file.len().next_multiple_of(page_size()),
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
                dispatch.kernel.name
            );
            encode(
                &encoder,
                &self.pipelines.borrow()[&dispatch.kernel],
                &dispatch,
            );
            work.kernels += 1;
            if work.kernels == KERNELS_PER_COMMAND_BUFFER {
                work.submit();
            }
            if let Some(profile) = &self.profile {
                let seconds = work.finish()?;
                let mut profile = profile.borrow_mut();
                let entry = profile.entry(dispatch.kernel.name).or_default();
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

/// What stores new keys and values, and what attends with one token and with many.
fn attention_kernels(head_dim: usize, precision: Precision) -> [Kernel; 3] {
    let store = match precision {
        Precision::Half => "store_cache_half",
        Precision::Full => "store_cache_float",
        Precision::Byte => "store_cache_byte",
    };
    let [one, batch] = match (precision, is_wide(head_dim)) {
        (Precision::Half, false) => ["attend_one_half", "attend_batch_half"],
        (Precision::Full, false) => ["attend_one_float", "attend_batch_float"],
        (Precision::Byte, false) => ["attend_one_byte", "attend_batch_byte"],
        (Precision::Half, true) => ["attend_one_half_wide", "attend_batch_half_wide"],
        (Precision::Full, true) => ["attend_one_float_wide", "attend_batch_float_wide"],
        (Precision::Byte, true) => ["attend_one_byte_wide", "attend_batch_byte_wide"],
    };
    let batch = Kernel {
        name: batch,
        head_dim: Some(head_dim),
    };
    [store.into(), one.into(), batch]
}

/// Whether heads are so large that their work is divided differently.
fn is_wide(head_dim: usize) -> bool {
    head_dim > 128
}

fn delta_params(shape: DeltaShape, tokens: usize) -> DeltaParams {
    DeltaParams {
        key_heads: shape.key_heads as u32,
        key_dim: shape.key_dim as u32,
        value_heads: shape.value_heads as u32,
        value_dim: shape.value_dim as u32,
        window: shape.window as u32,
        tokens: tokens as u32,
    }
}

fn attention_params(
    cache: &LayerCache,
    heads: usize,
    first_position: usize,
    tokens: usize,
) -> AttentionParams {
    AttentionParams {
        heads: heads as u32,
        kv_heads: cache.shape.kv_heads as u32,
        head_dim: cache.shape.head_dim as u32,
        capacity: cache.shape.capacity as u32,
        first_position: first_position as u32,
        tokens: tokens as u32,
    }
}

/// Attention reads whole blocks of 32 positions.
fn whole_blocks(shape: CacheShape) -> CacheShape {
    CacheShape {
        capacity: shape.capacity.next_multiple_of(32),
        ..shape
    }
}

/// Bytes that one head keeps of one position's key, and again of its value.
fn row_bytes(shape: CacheShape, precision: Precision) -> usize {
    match precision {
        Precision::Half => shape.head_dim * 2,
        Precision::Full => shape.head_dim * 4,
        // The scale follows the codes.
        Precision::Byte => shape.head_dim + size_of::<f32>(),
    }
}

/// Makes the CPU use every page in a range of bytes that nothing has used yet.
///
/// macOS leaves pages that only the GPU has used out of the process's footprint,
/// although they take memory like any other.
fn touch(memory: &MmapRaw, from: usize, to: usize) {
    assert!(to <= memory.len());
    for offset in (from..to).step_by(page_size()) {
        // SAFETY: the offset is inside the mapping. The page is still all zeroes,
        // so writing one changes nothing.
        unsafe { memory.as_mut_ptr().add(offset).write_volatile(0) };
    }
}

/// Moves the first `filled` positions of every head to where they belong at a
/// larger capacity. No kernel may be using the memory.
fn move_heads(memory: &MmapRaw, from: CacheShape, to: CacheShape, filled: usize, row: usize) {
    assert!(filled <= from.capacity && from.capacity <= to.capacity);
    assert!(to.rows() * row <= memory.len());
    // From the last head to the first, so that none lands on one that has yet to
    // move. The first is in place already.
    for head in (1..to.kv_heads).rev() {
        // SAFETY: both shapes fit in the memory, as checked above, so each head's
        // first `filled` rows are inside it. `copy` allows the two to overlap.
        unsafe {
            let start = memory.as_mut_ptr();
            std::ptr::copy(
                start.add(head * from.capacity * row),
                start.add(head * to.capacity * row),
                filled * row,
            );
        }
    }
}

fn page_size() -> usize {
    // SAFETY: sysconf only reads a constant.
    unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
}

impl Backend for Metal {
    const BATCH: usize = 512;
    const EXACT: bool = false;

    type Tensor = Tensor;
    type Matrix = Matrix;
    type Vector = Vector;
    type LayerCache = LayerCache;
    type DeltaWeights = DeltaMatrices;
    type DeltaState = DeltaState;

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
        self.prepare(kernels.one.into())?;
        self.prepare(kernels.batch.into())?;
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

    fn layer_cache(
        &self,
        shape: CacheShape,
        limit: usize,
        precision: Precision,
    ) -> Result<LayerCache> {
        if shape.head_dim > 256 {
            bail!(
                "the Metal backend supports up to 256 values per head, not {}",
                shape.head_dim
            );
        }
        for kernel in attention_kernels(shape.head_dim, precision) {
            self.prepare(kernel)?;
        }
        let shape = whole_blocks(shape);
        let most = whole_blocks(CacheShape {
            capacity: limit,
            ..shape
        });
        let row = row_bytes(shape, precision);
        let growing = || self.growing(shape.rows() * row, most.rows() * row);
        Ok(LayerCache {
            shape,
            keys: growing()?,
            values: growing()?,
            precision,
        })
    }

    /// Metal cannot extend a buffer, so this makes longer ones over the same
    /// memory. Copying to new memory raised the peak by more than a third: macOS
    /// counts memory that the GPU has just used for some time after it is freed.
    fn grow_cache(&self, cache: &mut LayerCache, capacity: usize, filled: usize) -> Result<()> {
        if capacity <= cache.shape.capacity {
            return Ok(());
        }
        // Kernels that are still running may use what is about to move.
        autoreleasepool(|_| self.work.borrow_mut().finish())?;
        let to = whole_blocks(CacheShape {
            capacity,
            ..cache.shape
        });
        let row = row_bytes(to, cache.precision);
        // Before anything moves, so that a failure leaves the cache as it was.
        let extend = |old: &Growing| self.cover(&old.memory, old.buffer.length(), to.rows() * row);
        let keys = extend(&cache.keys)?;
        let values = extend(&cache.values)?;
        for (growing, buffer) in [(&mut cache.keys, keys), (&mut cache.values, values)] {
            move_heads(&growing.memory, cache.shape, to, filled, row);
            growing.buffer = buffer;
        }
        cache.shape = to;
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
            kernel: kernel.into(),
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
        assert!(x.cols.is_multiple_of(weight.len));
        let out = self.new_tensor(x.rows, x.cols)?;
        self.record(Dispatch {
            kernel: "rms_norm".into(),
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
            grid: Grid::Groups([x.rows * x.cols / weight.len, 1, 1], 1),
        })?;
        Ok(out)
    }

    fn prepare_heads(
        &self,
        x: Tensor,
        weight: &Vector,
        eps: f32,
        rotation: &Tensor,
        rotary_dim: usize,
    ) -> Result<Tensor> {
        if !rotary_dim.is_multiple_of(8) {
            bail!("the Metal backend rotates a multiple of 8 values, not {rotary_dim}");
        }
        assert_eq!((rotation.rows, rotation.cols), (x.rows, rotary_dim));
        self.record(Dispatch {
            kernel: "prepare_heads".into(),
            params: Some(&HeadParams {
                dim: weight.len as u32,
                rotary_dim: rotary_dim as u32,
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

    fn store(
        &self,
        keys: &Tensor,
        values: &Tensor,
        cache: &mut LayerCache,
        first_position: usize,
    ) -> Result<()> {
        let CacheShape {
            kv_heads,
            head_dim,
            capacity,
        } = cache.shape;
        let tokens = keys.rows;
        assert!(first_position + tokens <= capacity);
        assert_eq!(keys.cols, kv_heads * head_dim);
        assert_eq!((values.rows, values.cols), (tokens, keys.cols));
        let [store, ..] = attention_kernels(head_dim, cache.precision);
        self.record(Dispatch {
            kernel: store,
            params: Some(&attention_params(cache, kv_heads, first_position, tokens)),
            buffers: &[
                (&keys.buffer, keys.offset),
                (&values.buffer, values.offset),
                (&cache.keys.buffer, 0),
                (&cache.values.buffer, 0),
            ],
            scratch: &[],
            grid: match cache.precision {
                Precision::Byte => Grid::Groups([kv_heads, tokens, 1], 1),
                _ => Grid::Threads([head_dim / 4, kv_heads, tokens]),
            },
        })
    }

    fn read_cache(&self, cache: &LayerCache, filled: usize) -> Result<[Vec<f32>; 2]> {
        autoreleasepool(|_| self.work.borrow_mut().finish())?;
        let (shape, stored) = (cache.shape, [&cache.keys, &cache.values]);
        assert!(filled <= shape.capacity);
        // SAFETY: the GPU has finished, and nothing else writes to the cache while it is
        // borrowed here. The types are those that the kernels store.
        Ok(unsafe {
            match cache.precision {
                Precision::Half => stored.map(|s| s.unpack::<F16>(shape, filled)),
                Precision::Full => stored.map(|s| s.unpack::<f32>(shape, filled)),
                Precision::Byte => stored.map(|s| s.unpack::<i8>(shape, filled)),
            }
        })
    }

    fn attention(
        &self,
        queries: &Tensor,
        heads: usize,
        cache: &LayerCache,
        first_position: usize,
    ) -> Result<Tensor> {
        let CacheShape {
            kv_heads,
            head_dim,
            capacity,
        } = cache.shape;
        let tokens = queries.rows;
        if heads > 4 * kv_heads {
            bail!("the Metal backend supports up to 4 heads per key-value head");
        }
        assert!(first_position + tokens <= capacity);
        assert_eq!(queries.cols, heads * head_dim);
        let [_, one, batch] = attention_kernels(head_dim, cache.precision);

        let out = self.new_tensor(tokens, queries.cols)?;
        if tokens > 1 && is_wide(head_dim) && cache.precision == Precision::Full {
            // 32 keys of this size would fill all of the threadgroup memory. This cache
            // is only for checking, so it may be slow.
            for token in 0..tokens {
                let offset = token * queries.cols * size_of::<f32>();
                let from = (&queries.buffer, queries.offset + offset);
                let to = (&out.buffer, out.offset + offset);
                self.attend_one(one, from, to, heads, cache, first_position + token)?;
            }
            return Ok(out);
        }
        let from = (&queries.buffer, queries.offset);
        let to = (&out.buffer, out.offset);
        if tokens == 1 {
            self.attend_one(one, from, to, heads, cache, first_position)?;
            return Ok(out);
        }
        // 32 keys or values. For each SIMD-group, the scores of 8 tokens, and for each
        // team of them an 8x8 matrix.
        let number = match cache.precision {
            Precision::Full => size_of::<f32>(),
            Precision::Half | Precision::Byte => size_of::<u16>(),
        };
        let teams = BATCH_SIMDGROUPS / if is_wide(head_dim) { 4 } else { 2 };
        let scratch = [
            32 * head_dim * number,
            (BATCH_SIMDGROUPS * 8 * 32 + teams * 64) * size_of::<f32>(),
        ];
        self.record(Dispatch {
            kernel: batch,
            params: Some(&attention_params(cache, heads, first_position, tokens)),
            buffers: &[from, (&cache.keys.buffer, 0), (&cache.values.buffer, 0), to],
            scratch: &scratch,
            grid: Grid::Groups([heads, tokens.div_ceil(teams * 8), 1], BATCH_SIMDGROUPS),
        })?;
        Ok(out)
    }

    fn silu_gate(&self, gate: Tensor, up: &Tensor) -> Result<Tensor> {
        self.elementwise("silu_gate", gate, up)
    }

    fn sigmoid_gate(&self, x: Tensor, gate: &Tensor) -> Result<Tensor> {
        self.elementwise("sigmoid_gate", x, gate)
    }

    fn split(&self, x: &Tensor, dim: usize) -> Result<[Tensor; 2]> {
        assert!(x.cols.is_multiple_of(2 * dim) && dim.is_multiple_of(4));
        let first = self.new_tensor(x.rows, x.cols / 2)?;
        let second = self.new_tensor(x.rows, x.cols / 2)?;
        self.record(Dispatch {
            kernel: "split".into(),
            params: Some(&(dim as u32)),
            buffers: &[
                (&x.buffer, x.offset),
                (&first.buffer, first.offset),
                (&second.buffer, second.offset),
            ],
            scratch: &[],
            grid: Grid::Threads([x.rows * x.cols / 8, 1, 1]),
        })?;
        Ok([first, second])
    }

    fn delta_weights(&self, weights: DeltaWeights) -> Result<DeltaMatrices> {
        let shape = weights.shape;
        if shape.key_dim > 128 || !shape.key_dim.is_multiple_of(4) {
            bail!(
                "the Metal backend needs a multiple of 4 and up to 128 values per recurrent \
                 key, not {}",
                shape.key_dim
            );
        }
        if !shape.mixed().is_multiple_of(4) {
            bail!("the Metal backend needs recurrent layers with a multiple of 4 values");
        }
        for name in [
            "delta_convolve",
            "delta_history",
            "delta_normalise",
            "delta_factors",
            "delta_rule",
        ] {
            self.prepare(name.into())?;
        }
        let decay = weights.decay_rate.iter().zip(&weights.decay_bias);
        let decay: Vec<f32> = decay.flat_map(|(rate, bias)| [*rate, *bias]).collect();
        Ok(DeltaMatrices {
            shape,
            convolution: self.buffer_with(&weights.convolution)?,
            decay: self.buffer_with(&decay)?,
        })
    }

    fn delta_state(&self, shape: DeltaShape) -> Result<DeltaState> {
        // Writing the zeroes also makes macOS count the memory: see `touch`.
        Ok(DeltaState {
            shape,
            memory: self.buffer_with(&vec![0.0; shape.memory()])?,
            history: self.buffer_with(&vec![0.0; shape.history()])?,
        })
    }

    fn new_delta_state(&self, like: &DeltaState) -> Result<DeltaState> {
        self.delta_state(like.shape)
    }

    fn copy_delta_state(&self, from: &DeltaState, to: &mut DeltaState) -> Result<()> {
        autoreleasepool(|_| self.work.borrow_mut().finish())?;
        for (from, to) in [(&from.memory, &to.memory), (&from.history, &to.history)] {
            assert_eq!(from.length(), to.length());
            // SAFETY: both buffers are in shared memory and have this length, they are
            // different ones because `to` is borrowed mutably, and the GPU is idle.
            unsafe {
                let start = from.contents().cast::<u8>().as_ptr();
                let end = to.contents().cast::<u8>().as_ptr();
                std::ptr::copy_nonoverlapping(start, end, from.length());
            }
        }
        Ok(())
    }

    fn clear_delta_state(&self, state: &mut DeltaState) -> Result<()> {
        // What is still running may have failed, which is why the state is cleared.
        let _ = autoreleasepool(|_| self.work.borrow_mut().finish());
        for buffer in [&state.memory, &state.history] {
            // SAFETY: the buffer is in shared memory and has this length, and the GPU
            // is idle.
            unsafe {
                let start = buffer.contents().cast::<u8>().as_ptr();
                std::ptr::write_bytes(start, 0, buffer.length());
            }
        }
        Ok(())
    }

    fn delta_rule(
        &self,
        mixed: &Tensor,
        write: &Tensor,
        decay: &Tensor,
        weights: &DeltaMatrices,
        state: &mut DeltaState,
    ) -> Result<Tensor> {
        let shape = weights.shape;
        let tokens = mixed.rows;
        assert_eq!(mixed.cols, shape.mixed());
        for x in [write, decay] {
            assert_eq!((x.rows, x.cols), (tokens, shape.value_heads));
        }
        let params = delta_params(shape, tokens);
        let record = |name: &'static str, buffers: &[(&Buffer, usize)], grid| {
            self.record(Dispatch {
                kernel: name.into(),
                params: Some(&params),
                buffers,
                scratch: &[],
                grid,
            })
        };
        let from = (&mixed.buffer, mixed.offset);
        let history = (&state.history, 0);
        let blended = self.new_tensor(tokens, mixed.cols)?;
        let to = (&blended.buffer, blended.offset);
        record(
            "delta_convolve",
            &[from, history, (&weights.convolution, 0), to],
            Grid::Threads([mixed.cols / 4, tokens, 1]),
        )?;
        record(
            "delta_history",
            &[from, history],
            Grid::Threads([mixed.cols / 4, 1, 1]),
        )?;
        record(
            "delta_normalise",
            &[to],
            Grid::Groups([2 * shape.key_heads, tokens, 1], 1),
        )?;
        let factors = self.new_tensor(tokens, 2 * shape.value_heads)?;
        let factors = (&factors.buffer, factors.offset);
        record(
            "delta_factors",
            &[
                (&write.buffer, write.offset),
                (&decay.buffer, decay.offset),
                (&weights.decay, 0),
                factors,
            ],
            Grid::Threads([shape.value_heads, tokens, 1]),
        )?;
        let out = self.new_tensor(tokens, shape.values())?;
        record(
            "delta_rule",
            &[to, factors, (&state.memory, 0), (&out.buffer, out.offset)],
            Grid::Groups(
                [
                    shape.value_dim.div_ceil(DELTA_SIMDGROUPS),
                    shape.value_heads,
                    1,
                ],
                DELTA_SIMDGROUPS,
            ),
        )?;
        Ok(out)
    }

    fn add(&self, x: Tensor, y: &Tensor) -> Result<Tensor> {
        self.elementwise("add", x, y)
    }
}

impl Metal {
    /// Attends with the token at `position`. `from` and `to` are its queries and where
    /// the result goes.
    fn attend_one(
        &self,
        kernel: Kernel,
        from: (&Buffer, usize),
        to: (&Buffer, usize),
        heads: usize,
        cache: &LayerCache,
        position: usize,
    ) -> Result<()> {
        let CacheShape {
            kv_heads, head_dim, ..
        } = cache.shape;
        let sharing = heads / kv_heads;
        let most = ATTENTION_SIMDGROUPS * 128 / head_dim.max(128);
        let simdgroups = (most / sharing).min(MAX_SIMDGROUPS);
        self.record(Dispatch {
            kernel,
            params: Some(&attention_params(cache, heads, position, 1)),
            buffers: &[from, (&cache.keys.buffer, 0), (&cache.values.buffer, 0), to],
            scratch: &[
                simdgroups * sharing * head_dim * size_of::<f32>(),
                simdgroups * size_of::<[[f32; 4]; 2]>(),
            ],
            grid: Grid::Groups([kv_heads, 1, 1], simdgroups),
        })
    }

    /// Runs a kernel on each pair of values and returns the result in a new
    /// tensor: `x` may be one that the CPU wrote.
    fn elementwise(&self, kernel: &'static str, x: Tensor, y: &Tensor) -> Result<Tensor> {
        assert_eq!((x.rows, x.cols), (y.rows, y.cols));
        let out = self.new_tensor(x.rows, x.cols)?;
        self.record(Dispatch::<()> {
            kernel: kernel.into(),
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
