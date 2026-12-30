use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, OnceLock, RwLock};

/// Minimum input size (bytes) before the parallel sweeps are used; below this
/// the single-threaded path wins due to thread spawn overhead.
const PAR_MIN_PAR: usize = 1 << 20;

/// Override for the worker-thread count, settable via [`set_worker_threads`].
/// 0 means "not set, use `GRLBWT_THREADS` or the available parallelism".
static WORKER_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Override for the external-path chunk target in MiB, settable via
/// [`set_external_chunk_mb`].  0 means "not set, use
/// `GRLBWT_EXTERNAL_CHUNK_MB` or the memory-based default".
static EXTERNAL_CHUNK_MB: AtomicU64 = AtomicU64::new(0);

/// Override for the number of concurrently built external-path chunks,
/// settable via [`set_external_parallel`].  0 means "not set, use
/// `GRLBWT_EXTERNAL_PARALLEL` or the memory-based default".
static EXTERNAL_PARALLEL: AtomicUsize = AtomicUsize::new(0);

/// Set the number of worker threads used by the parallel phases of the
/// pipeline (file reads, scan/remap, statistics, L/S flag and bucket
/// construction, LMS naming and seed preparation, and BWT encoding).
/// Passing 0 restores the default (available parallelism, or `GRLBWT_THREADS`).
/// Values are clamped to 1..=32.  The S/L induction sweeps remain sequential
/// and do not depend on this setting, so output is identical for every count.
pub fn set_worker_threads(n: usize) {
    WORKER_THREADS.store(n.min(32), Ordering::Relaxed);
}

/// Set the target chunk size in MiB for the external-memory byte-collection
/// path.  This takes precedence over `GRLBWT_EXTERNAL_CHUNK_MB`; passing 0
/// restores the environment/default behavior.  The effective target is still
/// capped at 3.9 GB internally.
pub fn set_external_chunk_mb(mb: u64) {
    EXTERNAL_CHUNK_MB.store(mb, Ordering::Relaxed);
}

/// Set the number of chunks built concurrently by the external-memory
/// byte-collection path.  This takes precedence over
/// `GRLBWT_EXTERNAL_PARALLEL`; passing 0 restores the environment/default
/// behavior.  Values are clamped to 1..=32 (the effective count is also
/// bounded by the number of input chunks and worker threads).
pub fn set_external_parallel(n: usize) {
    EXTERNAL_PARALLEL.store(n.min(32), Ordering::Relaxed);
}

fn worker_count() -> usize {
    let forced = WORKER_THREADS.load(Ordering::Relaxed);
    if forced != 0 {
        return forced;
    }
    static DEFAULT: OnceLock<usize> = OnceLock::new();
    *DEFAULT.get_or_init(|| {
        if let Ok(v) = std::env::var("GRLBWT_THREADS") {
            if let Ok(n) = v.parse::<usize>() {
                if n > 0 {
                    return n.min(32);
                }
            }
        }
        std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1)
            .min(32)
    })
}

/// Largest input that uses the 32-bit suffix-array representation.  Larger
/// inputs automatically use 64-bit suffix indices.  Keeping the boundary at
/// `u32::MAX / 2` leaves ample headroom for encoded positions and tag
/// arithmetic in the 32-bit paths while still covering every input that fits
/// comfortably in 32-bit index arrays.
const MAX_U32_SA_INPUT: usize = (u32::MAX as usize) / 2;

/// Optional process-wide temporary directory override (set by the CLI's
/// `-T/--tmp` option or [`set_temp_directory`]).  When unset, the library
/// falls back to `std::env::temp_dir()`.
static TEMP_DIR_OVERRIDE: RwLock<Option<PathBuf>> = RwLock::new(None);

/// Set the directory used for temporary suffix arrays.  The path must name an
/// existing directory; pass `None` to restore the platform default.
pub fn set_temp_directory<P: AsRef<Path>>(path: Option<P>) -> io::Result<()> {
    match path {
        Some(p) => {
            let p = p.as_ref();
            let meta = std::fs::metadata(p)?;
            if !meta.is_dir() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("temporary path is not a directory: {}", p.display()),
                ));
            }
            *TEMP_DIR_OVERRIDE
                .write()
                .unwrap_or_else(|e| e.into_inner()) = Some(p.to_path_buf());
            Ok(())
        }
        None => {
            *TEMP_DIR_OVERRIDE
                .write()
                .unwrap_or_else(|e| e.into_inner()) = None;
            Ok(())
        }
    }
}

fn temp_directory_path() -> PathBuf {
    TEMP_DIR_OVERRIDE
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .unwrap_or_else(std::env::temp_dir)
}

fn mem_available_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

/// Best-effort available space query using the POSIX `df` utility.  Returns
/// `None` if the query cannot be performed, in which case callers skip the
/// check and rely on allocation/IO errors instead.
fn filesystem_available_bytes(path: &Path) -> Option<u64> {
    let out = std::process::Command::new("df")
        .arg("-Pk")
        .arg(path)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8(out.stdout).ok()?;
    let line = text.lines().rev().find(|l| !l.trim().is_empty())?;
    let fields: Vec<&str> = line.split_whitespace().collect();
    if fields.len() < 4 {
        return None;
    }
    let avail_kb = fields[3].parse::<u64>().ok()?;
    Some(avail_kb.saturating_mul(1024))
}

fn preflight_input(path: &str, _width: CellWidth) -> Result<(), String> {
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("Error: cannot open input file {}: {}", path, e))?;
    let len = meta.len();
    if len > usize::MAX as u64 {
        return Err(format!(
            "Error: input file is too large for this platform: {} bytes",
            len
        ));
    }
    Ok(())
}

fn preflight_output_space(out_path: &str) -> Result<(), String> {
    let path = Path::new(out_path);
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if let Ok(meta) = std::fs::metadata(parent) {
        if meta.is_dir() {
            if let Some(avail) = filesystem_available_bytes(parent) {
                if avail < 16 {
                    return Err(format!(
                        "Error: insufficient free space in output directory {}",
                        parent.display()
                    ));
                }
            }
        }
    }
    Ok(())
}

fn try_alloc_vec<T: Clone + Default>(n: usize, what: &str) -> io::Result<Vec<T>> {
    let mut v: Vec<T> = Vec::new();
    v.try_reserve_exact(n).map_err(|e| {
        io::Error::new(
            io::ErrorKind::OutOfMemory,
            format!("failed to allocate {} elements for {}: {}", n, what, e),
        )
    })?;
    v.resize(n, T::default());
    Ok(v)
}

/// Integer type used for suffix-array positions and SA-IS bucket cursors.
/// Small inputs use `u32` to keep memory bounded; inputs beyond what `u32`
/// can encode use `u64` without changing the algorithm or output.
trait Idx: Copy + Default + PartialEq + PartialOrd + Send + Sync + 'static {
    const BITS: u32;
    const BYTES: usize;

    fn zero() -> Self;
    fn one() -> Self;
    fn from_u64(v: u64) -> Self;
    fn from_usize(v: usize) -> Self {
        Self::from_u64(v as u64)
    }
    fn to_u64(self) -> u64;
    fn to_usize(self) -> usize {
        self.to_u64() as usize
    }
}

impl Idx for u32 {
    const BITS: u32 = 32;
    const BYTES: usize = 4;

    #[inline(always)]
    fn zero() -> Self {
        0
    }
    #[inline(always)]
    fn one() -> Self {
        1
    }
    #[inline(always)]
    fn from_u64(v: u64) -> Self {
        debug_assert!(v <= u32::MAX as u64);
        v as u32
    }
    #[inline(always)]
    fn to_u64(self) -> u64 {
        self as u64
    }
}

impl Idx for u64 {
    const BITS: u32 = 64;
    const BYTES: usize = 8;

    #[inline(always)]
    fn zero() -> Self {
        0
    }
    #[inline(always)]
    fn one() -> Self {
        1
    }
    #[inline(always)]
    fn from_u64(v: u64) -> Self {
        v
    }
    #[inline(always)]
    fn to_u64(self) -> u64 {
        self
    }
}

fn try_zeroed_idx<I: Idx>(n: usize, what: &str) -> io::Result<Vec<I>> {
    try_alloc_vec::<I>(n, what)
}

/// Read a whole file into memory.  For large regular files the bytes are
/// fetched by a few worker threads with positional reads into disjoint
/// slices of the destination buffer, which overlaps I/O and page faults.
/// `limit` optionally caps the number of bytes read; allocations are
/// fallible and return an I/O error instead of aborting on failure.
fn read_file_bytes_parallel(file: &File, limit: Option<u64>) -> io::Result<Vec<u8>> {
    let meta = file.metadata().ok();
    let file_len = meta.as_ref().map(|m| m.len()).unwrap_or(0);
    let hint = usize::try_from(file_len).unwrap_or(usize::MAX);
    let regular = meta.as_ref().map(|m| m.is_file()).unwrap_or(false);
    if regular {
        if let Some(lim) = limit {
            if file_len > lim {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "input file is too large: {} bytes (limit {} bytes)",
                        file_len, lim
                    ),
                ));
            }
        }
    }
    if hint == usize::MAX && regular && limit.is_none() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "input file is too large for this platform",
        ));
    }
    let threads = if hint >= PAR_MIN_PAR { worker_count() } else { 1 };
    if threads > 1 && regular && hint > 0 && hint != usize::MAX {
        let len = hint;
        let mut data = try_alloc_vec::<u8>(len, "input file")?;
        let chunk = len.div_ceil(threads);
        let res: io::Result<()> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            for (ti, part) in data.chunks_mut(chunk).enumerate() {
                let off = ti * chunk;
                handles.push(scope.spawn(move || -> io::Result<()> {
                    file.read_exact_at(part, off as u64)
                }));
            }
            for h in handles {
                h.join()
                    .map_err(|_| io::Error::other("read worker panicked"))??;
            }
            Ok(())
        });
        res?;
        // If the file grew since the metadata snapshot, append the tail so
        // the result matches a plain read_to_end.
        let mut off = len as u64;
        loop {
            let mut tmp = [0u8; 1 << 16];
            let n = file.read_at(&mut tmp, off)?;
            if n == 0 {
                break;
            }
            if let Some(lim) = limit {
                if off + n as u64 > lim {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("input file is too large (limit {} bytes)", lim),
                    ));
                }
            }
            data.try_reserve(n).map_err(|e| {
                io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    format!("failed to grow input buffer: {}", e),
                )
            })?;
            data.extend_from_slice(&tmp[..n]);
            off += n as u64;
        }
        return Ok(data);
    }
    let mut data: Vec<u8> = Vec::new();
    if regular && hint > 0 && hint != usize::MAX {
        data.try_reserve_exact(hint).map_err(|e| {
            io::Error::new(
                io::ErrorKind::OutOfMemory,
                format!("failed to allocate {} bytes for input file: {}", hint, e),
            )
        })?;
    }
    let mut reader = file.try_clone()?;
    let mut tmp = [0u8; 1 << 20];
    loop {
        let n = reader.read(&mut tmp)?;
        if n == 0 {
            break;
        }
        let new_len = data.len().saturating_add(n) as u64;
        if let Some(lim) = limit {
            if new_len > lim {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("input file is too large (limit {} bytes)", lim),
                ));
            }
        }
        data.try_reserve(n).map_err(|e| {
            io::Error::new(
                io::ErrorKind::OutOfMemory,
                format!("failed to grow input buffer: {}", e),
            )
        })?;
        data.extend_from_slice(&tmp[..n]);
    }
    Ok(data)
}

/// Read/write the grlBWT binary run-length encoded BWT format.
///
/// The on-disk header is two native `size_t` values (8 bytes each on the
/// supported 64-bit targets), followed by packed (symbol, length) records.
#[derive(Clone, Debug)]
pub struct Run {
    pub sym: u64,
    pub len: u64,
}

#[derive(Clone, Debug)]
pub struct RlBwt {
    pub sb: usize,
    pub fb: usize,
    pub runs: Vec<Run>,
}

fn read_le_var(buf: &[u8], width: usize) -> u64 {
    let mut v = 0u64;
    for i in 0..width {
        v |= (buf[i] as u64) << (8 * i);
    }
    v
}

fn write_le_var(out: &mut impl Write, value: u64, width: usize) -> io::Result<()> {
    let bytes = value.to_le_bytes();
    out.write_all(&bytes[..width])
}

impl RlBwt {
    pub fn read<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = File::open(path)?;
        let mut r = BufReader::new(file);
        let mut header = [0u8; 16];
        r.read_exact(&mut header)?;
        let sb = u64::from_le_bytes(header[0..8].try_into().unwrap()) as usize;
        let fb = u64::from_le_bytes(header[8..16].try_into().unwrap()) as usize;
        if sb + fb == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid BWT record width"));
        }
        let mut data = Vec::new();
        r.read_to_end(&mut data)?;
        let bpr = sb + fb;
        let n_runs = data.len() / bpr;
        let mut runs = Vec::with_capacity(n_runs);
        for i in 0..n_runs {
            let off = i * bpr;
            let sym = read_le_var(&data[off..off + sb], sb);
            let len = read_le_var(&data[off + sb..off + bpr], fb);
            runs.push(Run { sym, len });
        }
        Ok(Self { sb, fb, runs })
    }

    pub fn write<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        let file = File::create(path)?;
        let mut w = BufWriter::new(file);
        w.write_all(&(self.sb as u64).to_le_bytes())?;
        w.write_all(&(self.fb as u64).to_le_bytes())?;
        for run in &self.runs {
            write_le_var(&mut w, run.sym, self.sb)?;
            write_le_var(&mut w, run.len, self.fb)?;
        }
        w.flush()
    }

    pub fn plain_bwt(&self) -> Vec<u8> {
        let total: usize = self.runs.iter().map(|r| r.len as usize).sum();
        let mut out = Vec::with_capacity(total);
        for run in &self.runs {
            out.resize(out.len() + run.len as usize, run.sym as u8);
        }
        out
    }
}

pub fn sym_width(v: u64) -> usize {
    if v == 0 {
        0
    } else {
        64 - v.leading_zeros() as usize
    }
}

/// C `strtol(s, &end, 10)` semantics for the values used by the scripts:
/// skip leading whitespace, optional sign, decimal digits, clamp on overflow,
/// and stop at the first non-digit.
pub fn strtol(s: &str) -> i64 {
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() && (b[i] == b' ' || b[i] == b'\t' || b[i] == b'\n' || b[i] == b'\r' || b[i] == 0x0b || b[i] == 0x0c) {
        i += 1;
    }
    let mut neg = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        neg = b[i] == b'-';
        i += 1;
    }
    let mut any = false;
    let mut acc: i128 = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        any = true;
        if acc <= i64::MAX as i128 {
            acc = acc * 10 + (b[i] - b'0') as i128;
        }
        i += 1;
    }
    if !any {
        return 0;
    }
    if neg {
        let v = -acc;
        if v < i64::MIN as i128 {
            i64::MIN
        } else {
            v as i64
        }
    } else if acc > i64::MAX as i128 {
        i64::MAX
    } else {
        acc as i64
    }
}

/// Trigger the same signal a division by zero produces (used where the
/// reference tools divide by a zero run width after failing to open input).
pub fn raise_sigfpe() -> ! {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::asm!(
            "xor eax, eax",
            "xor edx, edx",
            "xor ecx, ecx",
            "div ecx",
            options(noreturn)
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        std::process::abort()
    }
}

pub fn int_ceil(a: usize, b: usize) -> usize {
    if a > 0 {
        1 + (a - 1) / b
    } else {
        0
    }
}

pub fn bytes_for_bits(bits: usize) -> usize {
    int_ceil(bits, 8)
}

pub fn next_power_of_two(v: usize) -> usize {
    if v == 0 {
        1
    } else {
        1usize << sym_width(v as u64)
    }
}

pub fn prev_power_of_two(v: usize) -> usize {
    if v == 0 {
        0
    } else {
        1usize << (sym_width(v as u64) - 1)
    }
}

// Sufficient linear-time suffix array construction (SA-IS).
fn sa_naive(s: &[usize]) -> Vec<usize> {
    let n = s.len();
    let mut sa: Vec<usize> = (0..n).collect();
    sa.sort_by(|&a, &b| {
        if a == b {
            return std::cmp::Ordering::Equal;
        }
        let mut i = a;
        let mut j = b;
        while i < n && j < n {
            if s[i] != s[j] {
                return s[i].cmp(&s[j]);
            }
            i += 1;
            j += 1;
        }
        i.cmp(&j)
    });
    sa
}

fn sa_doubling(s: &[usize]) -> Vec<usize> {
    let n = s.len();
    let mut sa: Vec<usize> = (0..n).collect();
    let mut rnk: Vec<isize> = s.iter().map(|&x| x as isize).collect();
    let mut tmp = vec![0isize; n];
    let mut k = 1usize;
    while k < n {
        let key = |x: usize| -> (isize, isize) {
            (rnk[x], if x + k < n { rnk[x + k] } else { -1 })
        };
        sa.sort_by_key(|&x| key(x));
        tmp[sa[0]] = 0;
        for i in 1..n {
            tmp[sa[i]] = tmp[sa[i - 1]]
                + if key(sa[i - 1]) < key(sa[i]) { 1 } else { 0 };
        }
        std::mem::swap(&mut tmp, &mut rnk);
        if rnk[sa[n - 1]] == n as isize - 1 {
            break;
        }
        k <<= 1;
    }
    sa
}

fn sa_is_inner(s: &[usize], upper: usize, naive: usize, doubling: usize) -> Vec<usize> {
    let n = s.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
    }
    if n == 2 {
        return if s[0] < s[1] { vec![0, 1] } else { vec![1, 0] };
    }
    if n < naive {
        return sa_naive(s);
    }
    if n < doubling {
        return sa_doubling(s);
    }

    let mut sa = vec![-1isize; n];
    // true means S-type
    let mut ls = vec![false; n];
    for i in (0..n - 1).rev() {
        ls[i] = if s[i] == s[i + 1] {
            ls[i + 1]
        } else {
            s[i] < s[i + 1]
        };
    }

    let mut sum_l = vec![0usize; upper + 2];
    let mut sum_s = vec![0usize; upper + 2];
    for i in 0..n {
        if !ls[i] {
            sum_s[s[i]] += 1;
        } else {
            sum_l[s[i] + 1] += 1;
        }
    }
    for i in 0..=upper {
        sum_s[i] += sum_l[i];
        if i < upper {
            sum_l[i + 1] += sum_s[i];
        }
    }

    let induce = |lms: &[usize], sa: &mut [isize]| {
        for x in sa.iter_mut() {
            *x = -1;
        }
        let mut buf = vec![0usize; upper + 2];
        buf[..=upper].copy_from_slice(&sum_s[..=upper]);
        for &d in lms {
            if d == n {
                continue;
            }
            sa[buf[s[d]]] = d as isize;
            buf[s[d]] += 1;
        }
        buf[..=upper].copy_from_slice(&sum_l[..=upper]);
        sa[buf[s[n - 1]]] = (n - 1) as isize;
        buf[s[n - 1]] += 1;
        for i in 0..n {
            let v = sa[i];
            if v >= 1 && !ls[v as usize - 1] {
                let u = v as usize - 1;
                sa[buf[s[u]]] = u as isize;
                buf[s[u]] += 1;
            }
        }
        buf[..=upper].copy_from_slice(&sum_l[..=upper]);
        for i in (0..n).rev() {
            let v = sa[i];
            if v >= 1 && ls[v as usize - 1] {
                let u = v as usize - 1;
                buf[s[u] + 1] -= 1;
                sa[buf[s[u] + 1]] = u as isize;
            }
        }
    };

    let mut lms_map = vec![-1isize; n + 1];
    let mut m = 0usize;
    for i in 1..n {
        if !ls[i - 1] && ls[i] {
            lms_map[i] = m as isize;
            m += 1;
        }
    }
    let mut lms = Vec::with_capacity(m);
    for i in 1..n {
        if !ls[i - 1] && ls[i] {
            lms.push(i);
        }
    }

    induce(&lms, &mut sa);

    if m > 0 {
        let mut sorted_lms = Vec::with_capacity(m);
        for &v in &sa {
            if v >= 0 {
                let vu = v as usize;
                if lms_map[vu] != -1 {
                    sorted_lms.push(vu);
                }
            }
        }
        let mut rec_s = vec![0usize; m];
        let mut rec_upper = 0usize;
        rec_s[lms_map[sorted_lms[0]] as usize] = 0;
        for i in 1..m {
            let mut l = sorted_lms[i - 1];
            let mut r = sorted_lms[i];
            let end_l = if lms_map[l] + 1 < m as isize {
                lms[(lms_map[l] + 1) as usize]
            } else {
                n
            };
            let end_r = if lms_map[r] + 1 < m as isize {
                lms[(lms_map[r] + 1) as usize]
            } else {
                n
            };
            let mut same = true;
            if end_l - l != end_r - r {
                same = false;
            } else {
                while l < end_l {
                    if s[l] != s[r] || ls[l] != ls[r] {
                        same = false;
                        break;
                    }
                    l += 1;
                    r += 1;
                }
            }
            if !same {
                rec_upper += 1;
            }
            rec_s[lms_map[sorted_lms[i]] as usize] = rec_upper;
        }
        let rec_sa = sa_is_inner(&rec_s, rec_upper, naive, doubling);
        for i in 0..m {
            sorted_lms[i] = lms[rec_sa[i]];
        }
        induce(&sorted_lms, &mut sa);
    }

    sa.into_iter().map(|x| x as usize).collect()
}

/// SA-IS for an integer sequence whose values are at most `upper`.
pub fn suffix_array(s: &[usize], upper: usize) -> Vec<usize> {
    sa_is_inner(s, upper, 10, 40)
}


// ---------------------------------------------------------------------------
// Compact, memory-efficient SA-IS for byte sequences.
//
// The general implementation above mirrors the reference logic using
// `usize`/`isize` vectors.  That is convenient for small inputs, but a
// 100 Mbp collection would need several gigabytes just for the suffix-array
// workspace.  The implementation below is the same SA-IS algorithm with
// packed type/LMS bit vectors, 32-bit suffix indices for inputs up to
// `MAX_U32_SA_INPUT`, and a deferred outer SA allocation around the recursive
// call.  Larger inputs take the generic 64-bit path further below.  It produces the exact same suffix
// order while keeping peak memory well below a gigabyte.
// ---------------------------------------------------------------------------

trait SaisSymbol: Copy {
    fn as_sym(self) -> usize;
}

impl SaisSymbol for u8 {
    #[inline]
    fn as_sym(self) -> usize {
        self as usize
    }
}

impl SaisSymbol for u32 {
    #[inline]
    fn as_sym(self) -> usize {
        self as usize
    }
}

struct PackedBits {
    words: Vec<u64>,
}

impl PackedBits {
    #[inline(always)]
    fn get(&self, i: usize) -> bool {
        debug_assert!(i < self.words.len() * 64);
        unsafe { ((*self.words.get_unchecked(i >> 6) >> (i & 63)) & 1) != 0 }
    }

    fn ones(&self, n: usize) -> BitOnes<'_> {
        BitOnes {
            words: &self.words,
            wi: 0,
            cur: 0,
            n,
        }
    }
}

struct BitOnes<'a> {
    words: &'a [u64],
    wi: usize,
    cur: u64,
    n: usize,
}

impl<'a> Iterator for BitOnes<'a> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        loop {
            if self.cur != 0 {
                let b = self.cur.trailing_zeros() as usize;
                self.cur &= self.cur - 1;
                let p = ((self.wi - 1) << 6) + b;
                if p < self.n {
                    return Some(p);
                }
            } else if self.wi < self.words.len() {
                self.cur = self.words[self.wi];
                self.wi += 1;
            } else {
                return None;
            }
        }
    }
}

/// Allocate a zero-filled `u32` vector and fault/zero all pages up front.
/// This keeps scattered SA-IS writes from taking page faults inside hot loops.
fn zeroed_u32(n: usize) -> Vec<u32> {
    let mut v = Vec::with_capacity(n);
    unsafe {
        std::ptr::write_bytes(v.as_mut_ptr(), 0, n);
        v.set_len(n);
    }
    v
}

#[inline(always)]
unsafe fn prefetch_read<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::x86_64::_mm_prefetch(ptr as *const i8, std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ptr;
    }
}

#[inline]
fn lms_rank<I: Idx>(bits: &PackedBits, pre: &[I], pos: usize) -> I {
    let w = pos >> 6;
    let b = pos & 63;
    let mask = if b == 63 {
        u64::MAX
    } else {
        (1u64 << (b + 1)) - 1
    };
    I::from_u64(pre[w].to_u64() + (bits.words[w] & mask).count_ones() as u64)
}

#[inline]
fn next_lms(bits: &PackedBits, n: usize, pos: usize) -> usize {
    let start = pos + 1;
    if start >= n {
        return n;
    }
    let mut w = start >> 6;
    let mut word = bits.words[w] & (!0u64 << (start & 63));
    loop {
        if word != 0 {
            let b = word.trailing_zeros() as usize;
            let p = (w << 6) + b;
            return if p < n { p } else { n };
        }
        w += 1;
        if w >= bits.words.len() {
            return n;
        }
        word = bits.words[w];
    }
}

/// Finish SA-IS induction after the LMS suffixes have been seeded into `sa`
/// and `buf` points at the start of the L-type buckets (`sum_l` copy).
fn induce_compact_tail<T: SaisSymbol>(
    s: &[T],
    n: usize,
    ls: &PackedBits,
    sum_l: &[u32],
    buf: &mut [u32],
    sa: &mut [u32],
) {
    let s_ptr = s.as_ptr();
    let sa_ptr = sa.as_mut_ptr();
    let buf_ptr = buf.as_mut_ptr();
    let ls_ptr = ls.words.as_ptr();
    unsafe {
        buf.copy_from_slice(sum_l);
        let last_c = (*s_ptr.add(n - 1)).as_sym();
        let pos = *buf_ptr.add(last_c) as usize;
        debug_assert!(pos < n);
        *sa_ptr.add(pos) = n as u32;
        *buf_ptr.add(last_c) = (pos + 1) as u32;

        // L-type induction.  Encoded values are position + 1, so a suffix
        // at encoded value `v` induces its predecessor at encoded `v - 1`.
        const PF: usize = 16;
        for i in 0..n {
            if i + PF < n {
                let vf = *sa_ptr.add(i + PF);
                if vf > 1 {
                    let uf = (vf - 2) as usize;
                    prefetch_read(s_ptr.add(uf));
                    prefetch_read(ls_ptr.add(uf >> 6));
                }
            }
            let v = *sa_ptr.add(i);
            if v > 1 {
                let u = (v - 2) as usize;
                if !ls.get(u) {
                    let c = (*s_ptr.add(u)).as_sym();
                    let pos = *buf_ptr.add(c) as usize;
                    debug_assert!(pos < n);
                    *sa_ptr.add(pos) = v - 1;
                    *buf_ptr.add(c) = (pos + 1) as u32;
                }
            }
        }
        buf.copy_from_slice(sum_l);
        for i in (0..n).rev() {
            if i >= PF {
                let vf = *sa_ptr.add(i - PF);
                if vf > 1 {
                    let uf = (vf - 2) as usize;
                    prefetch_read(s_ptr.add(uf));
                    prefetch_read(ls_ptr.add(uf >> 6));
                }
            }
            let v = *sa_ptr.add(i);
            if v > 1 {
                let u = (v - 2) as usize;
                if ls.get(u) {
                    let c = (*s_ptr.add(u)).as_sym();
                    let bucket = c + 1;
                    let pos = (*buf_ptr.add(bucket) - 1) as usize;
                    *buf_ptr.add(bucket) = pos as u32;
                    debug_assert!(pos < n);
                    *sa_ptr.add(pos) = v - 1;
                }
            }
        }
    }
}

/// Induce the suffix array into a freshly zeroed slice from an LMS position
/// iterator.
fn induce_compact<T: SaisSymbol, I: Iterator<Item = usize>>(
    s: &[T],
    n: usize,
    ls: &PackedBits,
    sum_l: &[u32],
    sum_s: &[u32],
    lms_iter: I,
    sa: &mut [u32],
) {
    debug_assert_eq!(sa.len(), n);
    debug_assert!(sa.iter().all(|&v| v == 0));
    let mut buf = zeroed_u32(sum_l.len());
    buf.copy_from_slice(sum_s);
    let s_ptr = s.as_ptr();
    let sa_ptr = sa.as_mut_ptr();
    let buf_ptr = buf.as_mut_ptr();
    unsafe {
        for d in lms_iter {
            let c = (*s_ptr.add(d)).as_sym();
            let pos = *buf_ptr.add(c) as usize;
            debug_assert!(pos < n);
            *sa_ptr.add(pos) = (d + 1) as u32;
            *buf_ptr.add(c) = (pos + 1) as u32;
        }
    }
    induce_compact_tail(s, n, ls, sum_l, &mut buf, sa);
}

/// Slice-seeded variant used for the final induction, where LMS positions
/// arrive in suffix-sorted order and their text symbols are random accesses.
/// Look-ahead prefetching hides much of that memory latency.
fn induce_compact_slice<T: SaisSymbol>(
    s: &[T],
    n: usize,
    ls: &PackedBits,
    sum_l: &[u32],
    sum_s: &[u32],
    lms_positions: &[u32],
    sa: &mut [u32],
) {
    debug_assert_eq!(sa.len(), n);
    debug_assert!(sa.iter().all(|&v| v == 0));
    let mut buf = zeroed_u32(sum_l.len());
    buf.copy_from_slice(sum_s);
    let s_ptr = s.as_ptr();
    let sa_ptr = sa.as_mut_ptr();
    let buf_ptr = buf.as_mut_ptr();
    let lms_ptr = lms_positions.as_ptr();
    let m = lms_positions.len();
    unsafe {
        const PF: usize = 24;
        let mut i = 0usize;
        while i < m {
            if i + PF < m {
                let d = *lms_ptr.add(i + PF) as usize;
                prefetch_read(s_ptr.add(d));
            }
            let d = *lms_ptr.add(i) as usize;
            let c = (*s_ptr.add(d)).as_sym();
            let pos = *buf_ptr.add(c) as usize;
            debug_assert!(pos < n);
            *sa_ptr.add(pos) = (d + 1) as u32;
            *buf_ptr.add(c) = (pos + 1) as u32;
            i += 1;
        }
    }
    induce_compact_tail(s, n, ls, sum_l, &mut buf, sa);
}

fn sa_is_compact<T: SaisSymbol>(s: &[T], upper: usize) -> Vec<u32> {
    let profile = std::env::var_os("GRLBWT_PROFILE").is_some();
    sa_is_compact_d(s, upper, 0, profile)
}

fn sa_is_compact_d<T: SaisSymbol>(s: &[T], upper: usize, depth: usize, profile: bool) -> Vec<u32> {
    let t_all = std::time::Instant::now();
    let t0 = std::time::Instant::now();
    let mut last_t = t0;
    let mut mark = |label: &str| {
        if profile {
            let now = std::time::Instant::now();
            eprintln!("{}{}: n={} upper={} dt={:.3}", "  ".repeat(depth), label, s.len(), upper, (now - last_t).as_secs_f64());
            last_t = now;
        }
    };
    let n = s.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1u32];
    }
    if n == 2 {
        return if s[0].as_sym() < s[1].as_sym() {
            vec![1, 2]
        } else {
            vec![2, 1]
        };
    }
    debug_assert!(n < u32::MAX as usize);

    // Packed S-type flags, built one 64-bit word at a time so the
    // equal-symbol chain stays in a register instead of bouncing through
    // the bitvector on every character.
    let words_len = (n + 63) / 64;
    let mut ls_words = vec![0u64; words_len];
    let mut next_s = false; // ls[n - 1] is L-type
    for w in (0..words_len).rev() {
        let start = w << 6;
        let end = ((w + 1) << 6).min(n - 1);
        let mut word = 0u64;
        if end > start {
            let mut mask = 1u64 << (end - start - 1);
            for i in (start..end).rev() {
                let a = s[i].as_sym();
                let b = s[i + 1].as_sym();
                let is_s = if a == b { next_s } else { a < b };
                if is_s {
                    word |= mask;
                }
                mask >>= 1;
                next_s = is_s;
            }
        }
        ls_words[w] = word;
    }
    let ls = PackedBits { words: ls_words };

    // LMS positions are exactly S positions preceded by L; compute all 64
    // lanes of each word with shifts/and/not plus popcount.
    let mut lms_words = vec![0u64; words_len];
    let mut lms_pre = Vec::with_capacity(words_len + 1);
    let mut lms_count = 0usize;
    for w in 0..words_len {
        let cur = ls.words[w];
        let prev_high = if w == 0 { 0 } else { ls.words[w - 1] >> 63 };
        let shifted = (cur << 1) | prev_high;
        let mut lms_w = cur & !shifted;
        if w == 0 {
            lms_w &= !1u64;
        }
        if w == words_len - 1 && (n & 63) != 0 {
            lms_w &= (1u64 << (n & 63)) - 1;
        }
        lms_words[w] = lms_w;
        lms_pre.push(lms_count as u32);
        lms_count += lms_w.count_ones() as usize;
    }
    lms_pre.push(lms_count as u32);
    let lms_bits = PackedBits { words: lms_words };
    mark(&format!("flags m={}", lms_count));

    let mut sum_l = vec![0u32; upper + 2];
    let mut sum_s = vec![0u32; upper + 2];
    for i in 0..n {
        let c = s[i].as_sym();
        if !ls.get(i) {
            sum_s[c] += 1;
        } else {
            sum_l[c + 1] += 1;
        }
    }
    for i in 0..=upper {
        sum_s[i] += sum_l[i];
        if i < upper {
            sum_l[i + 1] += sum_s[i];
        }
    }

    mark("buckets");
    // Initial induction from all LMS positions in text order.
    // vec![0; n] uses an allocator zero-fill; induce_compact requires this.
    let mut sa = zeroed_u32(n);
    induce_compact(s, n, &ls, &sum_l, &sum_s, lms_bits.ones(n), &mut sa);
    mark("initial induce");

    let mut rec_s = Vec::new();
    let mut rec_upper = 0usize;
    if lms_count > 0 {
        rec_s = zeroed_u32(lms_count);
        let mut prev_pos: usize = 0;
        let mut seen = 0usize;
        let sa_ptr = sa.as_ptr();
        let lms_words_ptr = lms_bits.words.as_ptr();
        let lms_pre_ptr = lms_pre.as_ptr();
        const PF: usize = 16;
        for i in 0..n {
            if i + PF < n {
                let vf = unsafe { *sa_ptr.add(i + PF) };
                if vf > 1 {
                    let pf = (vf - 1) as usize;
                    unsafe {
                        prefetch_read(lms_words_ptr.add(pf >> 6));
                        prefetch_read(lms_pre_ptr.add(pf >> 6));
                    }
                }
            }
            let v = unsafe { *sa_ptr.add(i) };
            if v == 0 {
                continue;
            }
            let p = (v - 1) as usize;
            if !lms_bits.get(p) {
                continue;
            }
            let rank = (lms_rank(&lms_bits, &lms_pre, p) - 1) as usize;
            if seen == 0 {
                rec_s[rank] = 0;
            } else {
                let l = prev_pos;
                let r = p;
                let end_l = next_lms(&lms_bits, n, l);
                let end_r = next_lms(&lms_bits, n, r);
                let mut same = end_l - l == end_r - r;
                if same {
                    let mut li = l;
                    let mut ri = r;
                    while li < end_l {
                        if s[li].as_sym() != s[ri].as_sym() || ls.get(li) != ls.get(ri) {
                            same = false;
                            break;
                        }
                        li += 1;
                        ri += 1;
                    }
                }
                if !same {
                    rec_upper += 1;
                }
                rec_s[rank] = rec_upper as u32;
            }
            prev_pos = p;
            seen += 1;
        }
        debug_assert_eq!(seen, lms_count);
    }

    mark("naming");
    // The rank/select bitvectors are no longer needed after naming except
    // for materializing the text-order LMS positions once.  Building that
    // array after dropping the large outer SA keeps peak memory down.
    drop(lms_pre);

    if lms_count > 0 {
        // The outer SA is not needed during the recursive construction.
        drop(sa);
        let mut lms_positions = Vec::with_capacity(lms_count);
        for p in lms_bits.ones(n) {
            lms_positions.push(p as u32);
        }
        drop(lms_bits);

        let mut rec_sa = if rec_upper + 1 == lms_count {
            // All LMS substrings have distinct names.  Since the first
            // symbol is unique per suffix, sorting suffixes is just
            // inverting the name permutation.  Recursive SAs use the same
            // position+1 encoding as the outer SA.
            let mut out = zeroed_u32(lms_count);
            for (idx, &name) in rec_s.iter().enumerate() {
                out[name as usize] = (idx + 1) as u32;
            }
            out
        } else {
            if profile {
                eprintln!("{}recurse m={} rec_upper={}", "  ".repeat(depth), lms_count, rec_upper);
            }
            let out = sa_is_compact_d(&rec_s, rec_upper, depth + 1, profile);
            // `rec_sa` is only a permutation of 1..=lms_count, so translate
            // it in place to actual LMS text positions and release the
            // lookup array before allocating the large final SA.
            out
        };
        for v in rec_sa.iter_mut() {
            *v = lms_positions[(*v - 1) as usize];
        }
        drop(lms_positions);
        mark("recursion");
        drop(rec_s);

        let mut final_sa = zeroed_u32(n);
        induce_compact_slice(s, n, &ls, &sum_l, &sum_s, &rec_sa, &mut final_sa);
        drop(rec_sa);
        mark("final induce");
        if profile {
            eprintln!("{}total {:.3}", "  ".repeat(depth), t_all.elapsed().as_secs_f64());
        }
        final_sa
    } else {
        // No LMS positions: the initial induction already placed every
        // suffix (e.g. monotone or all-equal inputs).  Reuse that result.
        mark("final induce(no lms)");
        sa
    }
}


// ---------------------------------------------------------------------------
// Memory-bounded SA-IS for large single-byte collections.
//
// The direct SA-IS path above keeps the full 32-bit suffix array in memory,
// which is fast but unnecessary for the BWT output: suffix-array entries are
// produced and consumed sequentially (with only a handful of monotone bucket
// write cursors).  For large byte collections we therefore keep the text's
// 3-bit-equivalent real alphabet in one byte per input symbol and back the SA
// with a small page cache over a temporary file.  The same SA-IS recurrence is
// used, including the recursive LMS naming pass, while the original text is
// released during recursion and reloaded afterwards.
// ---------------------------------------------------------------------------

trait SeqAccess {
    type Sym: Idx;
    fn get(&self, i: usize) -> Self::Sym;
    fn prefetch(&self, _i: usize) {}
    fn release_for_recursion(&mut self) {}
    fn restore_after_recursion(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct SliceSeq<'a, I: Idx> {
    data: &'a [I],
}

impl<'a, I: Idx> SeqAccess for SliceSeq<'a, I> {
    type Sym = I;
    #[inline(always)]
    fn get(&self, i: usize) -> I {
        unsafe { *self.data.get_unchecked(i) }
    }
    #[inline(always)]
    fn prefetch(&self, i: usize) {
        unsafe { prefetch_read(self.data.as_ptr().add(i)) };
    }
}

/// Transformed byte collection: real bytes are replaced by their dense rank
/// (`0..distinct_real`) and every separator becomes `marker`.  The i-th
/// separator's logical value is its ordinal `i`, recovered through a compact
/// prefix table and a short in-block scan (separators are rare in large
/// collections).
struct ByteSeq<I: Idx> {
    data: Vec<u8>,
    marker: u8,
    marker_word: u64,
    n_strings: usize,
    sep: u8,
    rank_of: [u8; 256],
    sep_pre: Vec<I>,
    path: String,
    raw_len: usize,
    /// External chunk sequences keep their buffer in memory during the
    /// recursive LMS call; reloading a multi-gigabyte chunk from the input
    /// file would add an extra full pass over the collection.
    keep_data: bool,
}

impl<I: Idx> ByteSeq<I> {
    fn scan_and_mark(
        data: &mut [u8],
        sep: u8,
        marker: u8,
        rank_of: &[u8; 256],
    ) -> io::Result<Vec<I>> {
        let n = data.len();
        let words = (n + 63) / 64;
        let threads = if n >= PAR_MIN_PAR { worker_count() } else { 1 };
        if threads <= 1 {
            let mut sep_pre = Vec::new();
            sep_pre.try_reserve_exact(words + 1).map_err(|e| {
                io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    format!("failed to allocate separator prefix table: {}", e),
                )
            })?;
            let mut sep_count = I::zero();
            for w in 0..words {
                sep_pre.push(sep_count);
                let start = w << 6;
                let end = (start + 64).min(n);
                for i in start..end {
                    let b = unsafe { *data.get_unchecked(i) };
                    if b == sep {
                        unsafe {
                            *data.get_unchecked_mut(i) = marker;
                        }
                        sep_count = I::from_u64(sep_count.to_u64() + 1);
                    } else {
                        unsafe {
                            *data.get_unchecked_mut(i) = rank_of[b as usize];
                        }
                    }
                }
            }
            sep_pre.push(sep_count);
            return Ok(sep_pre);
        }
        // Phase 1 (parallel): remap the bytes in place and count separators
        // per 64-byte block.  Chunks are whole blocks so blocks are
        // independent.  The per-block counts live directly in the returned
        // prefix table: they are prefix-summed in place, so no temporary
        // buffer is allocated and freed (which would also raise glibc's
        // dynamic mmap threshold and make later arrays stay in the heap).
        let mut sep_pre = try_zeroed_idx::<I>(words + 1, "separator prefix table")?;
        let chunk_words = words.div_ceil(threads);
        let chunk_bytes = chunk_words * 64;
        std::thread::scope(|scope| {
            let mut data_chunks = data.chunks_mut(chunk_bytes);
            let mut count_chunks = sep_pre[..words].chunks_mut(chunk_words);
            let mut handles = Vec::with_capacity(threads);
            while let (Some(dc), Some(cc)) = (data_chunks.next(), count_chunks.next()) {
                handles.push(scope.spawn(move || {
                    for (bi, blk) in dc.chunks_mut(64).enumerate() {
                        let mut c = 0u32;
                        for byte in blk.iter_mut() {
                            let b = *byte;
                            if b == sep {
                                *byte = marker;
                                c += 1;
                            } else {
                                *byte = rank_of[b as usize];
                            }
                        }
                        cc[bi] = I::from_u64(c as u64);
                    }
                }));
            }
            for h in handles {
                h.join().expect("scan worker panicked");
            }
        });
        // Phase 2: exclusive prefix sum over the per-block counts, in place.
        let mut acc = 0u64;
        for slot in sep_pre[..words].iter_mut() {
            let c = slot.to_u64();
            *slot = I::from_u64(acc);
            acc += c;
        }
        sep_pre[words] = I::from_u64(acc);
        Ok(sep_pre)
    }

    fn build_inner(
        mut data: Vec<u8>,
        sep: u8,
        marker: u8,
        rank_of: [u8; 256],
        n_strings: usize,
        path: String,
        keep_data: bool,
    ) -> io::Result<Self> {
        let sep_pre = Self::scan_and_mark(&mut data, sep, marker, &rank_of)?;
        let n = data.len();
        let sep_count = sep_pre.last().unwrap().to_usize();
        let marker_word = (marker as u64).wrapping_mul(0x0101_0101_0101_0101);
        debug_assert_eq!(sep_count, n_strings);
        Ok(Self {
            data,
            marker,
            marker_word,
            n_strings,
            sep,
            rank_of,
            sep_pre,
            path,
            raw_len: n,
            keep_data,
        })
    }

    fn build(
        data: Vec<u8>,
        sep: u8,
        marker: u8,
        rank_of: [u8; 256],
        n_strings: usize,
        path: String,
    ) -> io::Result<Self> {
        Self::build_inner(data, sep, marker, rank_of, n_strings, path, false)
    }

    fn build_chunk(
        data: Vec<u8>,
        sep: u8,
        marker: u8,
        rank_of: [u8; 256],
        n_strings: usize,
    ) -> io::Result<Self> {
        Self::build_inner(data, sep, marker, rank_of, n_strings, String::new(), true)
    }

    #[inline(always)]
    fn sep_rank(&self, i: usize) -> I {
        let w = i >> 6;
        let mut cnt = unsafe { self.sep_pre.get_unchecked(w).to_u64() };
        let mut j = w << 6;
        let ptr = self.data.as_ptr();
        // Count marker bytes in [w*64, i).  Compare 8 bytes at a time using
        // exact per-byte zero detection after XOR with the marker broadcast.
        const HI: u64 = 0x8080_8080_8080_8080;
        const LO: u64 = 0x0101_0101_0101_0101;
        let mw = self.marker_word;
        while j + 8 <= i {
            let word = unsafe { std::ptr::read_unaligned(ptr.add(j) as *const u64) };
            let x = word ^ mw;
            let t = ((x | HI).wrapping_sub(LO)) & HI;
            let eq = !t & !x & HI;
            cnt += eq.count_ones() as u64;
            j += 8;
        }
        while j < i {
            let b = unsafe { *ptr.add(j) };
            cnt += (b == self.marker) as u64;
            j += 1;
        }
        I::from_u64(cnt)
    }
}

impl<I: Idx> SeqAccess for ByteSeq<I> {
    type Sym = I;
    #[inline(always)]
    fn get(&self, i: usize) -> I {
        let b = unsafe { *self.data.get_unchecked(i) };
        if b == self.marker {
            self.sep_rank(i)
        } else {
            I::from_usize(self.n_strings + b as usize)
        }
    }

    #[inline(always)]
    fn prefetch(&self, i: usize) {
        unsafe { prefetch_read(self.data.as_ptr().add(i)) };
    }

    fn release_for_recursion(&mut self) {
        if self.keep_data {
            return;
        }
        // The original text (and its separator prefix table) is rebuilt after
        // the recursive LMS sort; keeping it alive during recursion would
        // overlap two large independent structures for no benefit.
        self.data = Vec::new();
        self.sep_pre = Vec::new();
    }

    fn restore_after_recursion(&mut self) -> io::Result<()> {
        if self.keep_data {
            return Ok(());
        }
        let f = File::open(&self.path)?;
        let mut data = read_file_bytes_parallel(&f, Some(self.raw_len as u64))?;
        if data.len() != self.raw_len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "input file changed while building BWT",
            ));
        }
        let sep = self.sep;
        let marker = self.marker;
        let rank_of = self.rank_of;
        self.sep_pre = Self::scan_and_mark(&mut data, sep, marker, &rank_of)?;
        self.data = data;
        Ok(())
    }
}

struct TempCtx {
    pid: u32,
    force_disk: bool,
    /// Keep SA-IS suffix arrays in memory even when their length would
    /// normally select the disk-backed store.  Used by the external-memory
    /// collection path, where each chunk is sized to fit comfortably.
    force_mem_sa: bool,
    top_n: usize,
    prefix_elems: usize,
    dir: PathBuf,
}

impl TempCtx {
    fn new(min_free_bytes: u64) -> io::Result<Self> {
        let dir = temp_directory_path();
        let meta = std::fs::metadata(&dir).map_err(|e| {
            io::Error::new(
                e.kind(),
                format!("temporary directory {}: {}", dir.display(), e),
            )
        })?;
        if !meta.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("temporary path is not a directory: {}", dir.display()),
            ));
        }
        if let Some(avail) = filesystem_available_bytes(&dir) {
            if min_free_bytes > avail {
                return Err(io::Error::new(
                    io::ErrorKind::Other,
                    format!(
                        "insufficient free space in temporary directory {}: need at least {} MiB, {} MiB available",
                        dir.display(),
                        min_free_bytes.div_ceil(1 << 20),
                        avail / (1 << 20)
                    ),
                ));
            }
        }
        Ok(Self {
            pid: std::process::id(),
            force_disk: std::env::var_os("GRLBWT_FORCE_DISK_SA").is_some(),
            force_mem_sa: false,
            top_n: 0,
            prefix_elems: 0,
            dir,
        })
    }

    fn create_file(&self) -> io::Result<(File, PathBuf)> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        loop {
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = self
                .dir
                .join(format!("grlbwt_rs_{}_{}.sa", self.pid, id));
            match OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(f) => return Ok((f, path)),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(io::Error::new(
                        e.kind(),
                        format!("cannot create temporary suffix-array file in {}: {}", self.dir.display(), e),
                    ))
                }
            }
        }
    }
}

const D_PAGE_SHIFT: usize = 16; // 64 KiB pages
const D_PAGE_SIZE: usize = 1 << D_PAGE_SHIFT;
const D_SETS: usize = 16;
const D_WAYS: usize = 4;
const D_SLOTS: usize = D_SETS * D_WAYS; // 4 MiB of cached pages
const D_EMPTY_KEY: u64 = u64::MAX;
const D_CHUNK_BYTES: usize = 1 << 20; // 1 MiB sequential scan buffer
const DISK_SA_THRESHOLD: usize = 50_000_000;
const REBUILD_WORKSPACE_THRESHOLD: usize = 5_000_000;

struct DiskSa<I: Idx> {
    file: File,
    path: PathBuf,
    total_elems: usize,
    total_bytes: usize,
    keys: [u64; D_SLOTS],
    dirty: [bool; D_SLOTS],
    next_way: [u8; D_SETS],
    slot_buf: Vec<u8>,
    chunk_buf: Vec<u8>,
    chunk_start: usize,
    chunk_elems: usize,
    prefix_elems: usize,
    prefix: Vec<I>,
    initialized: Vec<u64>,
}

impl<I: Idx> DiskSa<I> {
    fn new(total_elems: usize, temp: &TempCtx) -> io::Result<Self> {
        let (file, path) = temp.create_file()?;
        let build = (|| -> io::Result<Self> {
            let total_bytes = total_elems
                .checked_mul(I::BYTES)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "SA too large"))?;
            file.set_len(total_bytes as u64)?;
            let npages = total_bytes.div_ceil(D_PAGE_SIZE);
            let prefix_elems = if total_elems == temp.top_n && total_elems >= DISK_SA_THRESHOLD {
                temp.prefix_elems.min(total_elems)
            } else {
                0
            };
            let slot_buf = try_alloc_vec::<u8>(D_SLOTS * D_PAGE_SIZE, "disk SA page cache")?;
            let chunk_buf = try_alloc_vec::<u8>(D_CHUNK_BYTES, "disk SA scan buffer")?;
            let prefix = try_zeroed_idx::<I>(prefix_elems, "top-level SA prefix")?;
            let initialized = try_alloc_vec::<u64>(npages.div_ceil(64), "disk SA page map")?;
            Ok(Self {
                file,
                path: path.clone(),
                total_elems,
                total_bytes,
                keys: [D_EMPTY_KEY; D_SLOTS],
                dirty: [false; D_SLOTS],
                next_way: [0u8; D_SETS],
                slot_buf,
                chunk_buf,
                chunk_start: usize::MAX,
                chunk_elems: 0,
                prefix_elems,
                prefix,
                initialized,
            })
        })();
        match build {
            Ok(v) => Ok(v),
            Err(e) => {
                let _ = std::fs::remove_file(&path);
                Err(e)
            }
        }
    }

    #[inline(always)]
    fn set_of(page: u64) -> usize {
        let bits = D_SETS.trailing_zeros();
        ((page.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> (64 - bits)) as usize
    }

    fn flush_slot(&mut self, slot: usize) -> io::Result<()> {
        if !self.dirty[slot] {
            return Ok(());
        }
        let page = self.keys[slot];
        debug_assert!(page != D_EMPTY_KEY);
        let byte_off = page * (D_PAGE_SIZE as u64);
        if byte_off < self.total_bytes as u64 {
            let len = ((self.total_bytes as u64 - byte_off) as usize).min(D_PAGE_SIZE);
            let start = slot * D_PAGE_SIZE;
            self.file
                .write_all_at(&self.slot_buf[start..start + len], byte_off)
                .map_err(|e| {
                    io::Error::new(
                        e.kind(),
                        format!(
                            "temporary suffix-array write failed ({}): {}",
                            self.path.display(),
                            e
                        ),
                    )
                })?;
        }
        self.dirty[slot] = false;
        Ok(())
    }

    #[inline(always)]
    fn slot_for_page(&mut self, page: u64) -> io::Result<usize> {
        let base = Self::set_of(page) * D_WAYS;
        for w in 0..D_WAYS {
            let s = base + w;
            if self.keys[s] == page {
                return Ok(s);
            }
        }
        let mut chosen = usize::MAX;
        for w in 0..D_WAYS {
            let s = base + w;
            if self.keys[s] == D_EMPTY_KEY {
                chosen = s;
                break;
            }
        }
        if chosen == usize::MAX {
            let set = base / D_WAYS;
            let w = self.next_way[set] as usize;
            self.next_way[set] = ((w + 1) % D_WAYS) as u8;
            chosen = base + w;
            self.flush_slot(chosen)?;
        }
        self.keys[chosen] = page;
        self.dirty[chosen] = false;
        let byte_off = page * (D_PAGE_SIZE as u64);
        if byte_off < self.total_bytes as u64 {
            let len = ((self.total_bytes as u64 - byte_off) as usize).min(D_PAGE_SIZE);
            let start = chosen * D_PAGE_SIZE;
            let was_init = (self.initialized[(page >> 6) as usize] >> (page & 63)) & 1 != 0;
            if was_init {
                self.file
                    .read_exact_at(&mut self.slot_buf[start..start + len], byte_off)
                    .map_err(|e| {
                        io::Error::new(
                            e.kind(),
                            format!(
                                "temporary suffix-array read failed ({}): {}",
                                self.path.display(),
                                e
                            ),
                        )
                    })?;
            } else {
                self.slot_buf[start..start + len].fill(0);
            }
        }
        Ok(chosen)
    }

    #[inline(never)]
    fn load_chunk(&mut self, elem: usize) -> io::Result<()> {
        let chunk_elems_max = D_CHUNK_BYTES / I::BYTES;
        let start = elem & !(chunk_elems_max - 1);
        let elems = (self.total_elems - start).min(chunk_elems_max);
        let bytes = elems * I::BYTES;
        let byte_off = (start as u64) * (I::BYTES as u64);
        self.file
            .read_exact_at(&mut self.chunk_buf[..bytes], byte_off)
            .map_err(|e| {
                io::Error::new(
                    e.kind(),
                    format!(
                        "temporary suffix-array scan failed ({}): {}",
                        self.path.display(),
                        e
                    ),
                )
            })?;
        // Overlay pages that are still dirty in the write cache.
        let chunk_end = byte_off + bytes as u64;
        for s in 0..D_SLOTS {
            if self.keys[s] == D_EMPTY_KEY || !self.dirty[s] {
                continue;
            }
            let pstart = self.keys[s] * (D_PAGE_SIZE as u64);
            let pend = pstart + D_PAGE_SIZE as u64;
            if pstart < chunk_end && pend > byte_off {
                let a = pstart.max(byte_off);
                let b = pend.min(chunk_end);
                let len = (b - a) as usize;
                let src = s * D_PAGE_SIZE + (a - pstart) as usize;
                let dst = (a - byte_off) as usize;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        self.slot_buf.as_ptr().add(src),
                        self.chunk_buf.as_mut_ptr().add(dst),
                        len,
                    );
                }
            }
        }
        self.chunk_start = start;
        self.chunk_elems = elems;
        Ok(())
    }

    #[inline(always)]
    fn get(&mut self, i: usize) -> io::Result<I> {
        if i < self.prefix_elems {
            return Ok(unsafe { *self.prefix.get_unchecked(i) });
        }
        if i < self.chunk_start || i >= self.chunk_start + self.chunk_elems {
            self.load_chunk(i)?;
        }
        let off = (i - self.chunk_start) * I::BYTES;
        Ok(unsafe {
            std::ptr::read_unaligned(self.chunk_buf.as_ptr().add(off) as *const I)
        })
    }

    #[inline(always)]
    fn peek(&self, i: usize) -> Option<I> {
        if i < self.prefix_elems {
            return Some(unsafe { *self.prefix.get_unchecked(i) });
        }
        if i >= self.chunk_start && i < self.chunk_start + self.chunk_elems {
            let off = (i - self.chunk_start) * I::BYTES;
            Some(unsafe {
                std::ptr::read_unaligned(self.chunk_buf.as_ptr().add(off) as *const I)
            })
        } else {
            None
        }
    }

    #[inline(always)]
    fn set(&mut self, i: usize, v: I) -> io::Result<()> {
        if i < self.prefix_elems {
            unsafe {
                *self.prefix.get_unchecked_mut(i) = v;
            }
            return Ok(());
        }
        let byte = i * I::BYTES;
        let page = (byte >> D_PAGE_SHIFT) as u64;
        let off = byte & (D_PAGE_SIZE - 1);
        let slot = self.slot_for_page(page)?;
        self.initialized[(page >> 6) as usize] |= 1u64 << (page & 63);
        let p = slot * D_PAGE_SIZE + off;
        unsafe {
            std::ptr::write_unaligned(self.slot_buf.as_mut_ptr().add(p) as *mut I, v);
        }
        self.dirty[slot] = true;
        if i >= self.chunk_start && i < self.chunk_start + self.chunk_elems {
            let co = (i - self.chunk_start) * I::BYTES;
            unsafe {
                std::ptr::write_unaligned(self.chunk_buf.as_mut_ptr().add(co) as *mut I, v);
            }
        }
        Ok(())
    }

    fn flush_dirty(&mut self) -> io::Result<()> {
        for s in 0..D_SLOTS {
            if self.keys[s] != D_EMPTY_KEY {
                self.flush_slot(s)?;
            }
        }
        Ok(())
    }
}

/// Read-only access to a suffix array for parallel phases.  The disk cache
/// must be flushed before a `Disk` source is handed out; readers then use
/// positional reads directly from the temporary file with their own buffers.
#[derive(Clone, Copy)]
enum SaSource<'a, I: Idx> {
    Mem(&'a [I]),
    /// Disk-backed array.  The first `prefix.len()` entries live only in the
    /// in-memory `prefix` cache (the top-level separator positions) and are
    /// not present in the temporary file, so readers must consult `prefix`
    /// before falling back to positional reads.
    Disk { file: &'a File, prefix: &'a [I] },
}

impl<I: Idx> Drop for DiskSa<I> {
    fn drop(&mut self) {
        for s in 0..D_SLOTS {
            if self.keys[s] != D_EMPTY_KEY {
                let _ = self.flush_slot(s);
            }
        }
        let _ = std::fs::remove_file(&self.path);
    }
}

enum SaStore<I: Idx> {
    Mem(Vec<I>),
    Disk(DiskSa<I>),
}

/// Write an in-memory SA to a fresh temporary file and return it as a
/// disk-backed store.  Used right before returning from large recursion
/// levels: the parent only ever scans the result sequentially, so keeping
/// it on disk drops the peak resident set by the full SA size.
fn mem_sa_to_disk<I: Idx>(sa: Vec<I>, temp: &TempCtx) -> io::Result<SaStore<I>> {
    let bytes = unsafe {
        std::slice::from_raw_parts(sa.as_ptr() as *const u8, sa.len() * I::BYTES)
    };
    let mut d = DiskSa::<I>::new(sa.len(), temp)?;
    d.file.write_all_at(bytes, 0)?;
    // Every page holds fully-written data now; nothing to synthesize as zero.
    for slot in d.initialized.iter_mut() {
        *slot = u64::MAX;
    }
    Ok(SaStore::Disk(d))
}

const MEM_SA_DISK_THRESHOLD: usize = 16_000_000; // elements (64 MiB for u32)

fn finalize_sa_store<I: Idx>(sa: SaStore<I>, temp: &TempCtx) -> io::Result<SaStore<I>> {
    if let SaStore::Mem(v) = sa {
        if v.len() >= MEM_SA_DISK_THRESHOLD && !temp.force_mem_sa {
            return mem_sa_to_disk(v, temp);
        }
        Ok(SaStore::Mem(v))
    } else {
        Ok(sa)
    }
}

impl<I: Idx> SaStore<I> {
    fn new_zeroed(n: usize, temp: &TempCtx) -> io::Result<Self> {
        if !temp.force_mem_sa && (temp.force_disk || n >= DISK_SA_THRESHOLD) {
            Ok(SaStore::Disk(DiskSa::new(n, temp)?))
        } else {
            Ok(SaStore::Mem(try_zeroed_idx::<I>(n, "suffix array")?))
        }
    }

    #[inline(always)]
    fn get(&mut self, i: usize) -> io::Result<I> {
        match self {
            SaStore::Mem(v) => Ok(unsafe { *v.get_unchecked(i) }),
            SaStore::Disk(d) => d.get(i),
        }
    }

    #[inline(always)]
    fn peek(&self, i: usize) -> Option<I> {
        match self {
            SaStore::Mem(v) => Some(unsafe { *v.get_unchecked(i) }),
            SaStore::Disk(d) => d.peek(i),
        }
    }

    #[inline(always)]
    fn set(&mut self, i: usize, v: I) -> io::Result<()> {
        match self {
            SaStore::Mem(a) => {
                unsafe {
                    *a.get_unchecked_mut(i) = v;
                }
                Ok(())
            }
            SaStore::Disk(d) => d.set(i, v),
        }
    }

    fn flush_dirty(&mut self) -> io::Result<()> {
        if let SaStore::Disk(d) = self {
            d.flush_dirty()?;
        }
        Ok(())
    }

    fn read_source(&self) -> SaSource<'_, I> {
        match self {
            SaStore::Mem(v) => SaSource::Mem(v),
            SaStore::Disk(d) => SaSource::Disk {
                file: &d.file,
                prefix: &d.prefix,
            },
        }
    }
}

/// Feed the entries of `source[start..end]` to `f`, reading disk-backed
/// ranges through the caller's scratch buffer in contiguous blocks.
#[inline]
fn scan_sa_range<I: Idx, F: FnMut(I)>(
    source: SaSource<'_, I>,
    start: usize,
    end: usize,
    buf: &mut [I],
    mut f: F,
) -> io::Result<()> {
    match source {
        SaSource::Mem(m) => {
            for &v in &m[start..end] {
                f(v);
            }
            Ok(())
        }
        SaSource::Disk { file, prefix } => {
            let mut pos = start;
            if pos < end && pos < prefix.len() {
                let upto = end.min(prefix.len());
                for &v in &prefix[pos..upto] {
                    f(v);
                }
                pos = upto;
            }
            while pos < end {
                let cnt = (end - pos).min(buf.len());
                let out = &mut buf[..cnt];
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, cnt * I::BYTES)
                };
                file.read_exact_at(bytes, (pos as u64) * (I::BYTES as u64))
                    .map_err(|e| {
                        io::Error::new(
                            e.kind(),
                            format!("temporary suffix-array read failed: {}", e),
                        )
                    })?;
                for &v in out.iter() {
                    f(v);
                }
                pos += cnt;
            }
            Ok(())
        }
    }
}

/// Fill `out` with the entries `source[start..start + out.len()]`, handling
/// the in-memory prefix of a disk-backed top-level suffix array.
#[inline]
fn read_sa_range<I: Idx>(
    source: SaSource<'_, I>,
    start: usize,
    out: &mut [I],
) -> io::Result<()> {
    match source {
        SaSource::Mem(m) => {
            out.copy_from_slice(&m[start..start + out.len()]);
            Ok(())
        }
        SaSource::Disk { file, prefix } => {
            let len = out.len();
            let mut j = 0usize;
            if start < prefix.len() {
                let n = len.min(prefix.len() - start);
                out[..n].copy_from_slice(&prefix[start..start + n]);
                j = n;
            }
            if j < len {
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(
                        out.as_mut_ptr().add(j) as *mut u8,
                        (len - j) * I::BYTES,
                    )
                };
                file.read_exact_at(bytes, ((start + j) as u64) * (I::BYTES as u64))
                    .map_err(|e| {
                        io::Error::new(
                            e.kind(),
                            format!("temporary suffix-array read failed: {}", e),
                        )
                    })?;
            }
            Ok(())
        }
    }
}

#[inline(always)]
fn prefetch_ls_word(bits: &PackedBits, pos: usize) {
    unsafe { prefetch_read(bits.words.as_ptr().add(pos >> 6)) };
}

/// Induce all L- and S-type suffixes into an SA whose LMS slots have already
/// been seeded.  This mirrors `induce_compact_tail` but operates through the
/// sequential/cached SA store.
fn induce_store_tail<I: Idx, S: SeqAccess<Sym = I>>(
    s: &S,
    n: usize,
    ls: &PackedBits,
    sum_l: &[I],
    buf: &mut [I],
    sa: &mut SaStore<I>,
) -> io::Result<()> {
    let profile = std::env::var_os("GRLBWT_PROFILE").is_some();
    let t0 = std::time::Instant::now();
    buf.copy_from_slice(sum_l);
    let last_c = s.get(n - 1).to_usize();
    let pos = buf[last_c].to_usize();
    debug_assert!(pos < n);
    sa.set(pos, I::from_usize(n))?;
    buf[last_c] = I::from_usize(pos + 1);

    const PF: usize = 64;
    for i in 0..n {
        if i + PF < n {
            if let Some(vf) = sa.peek(i + PF) {
                if vf > I::one() {
                    let uf = (vf.to_u64() - 2) as usize;
                    s.prefetch(uf);
                    prefetch_ls_word(ls, uf);
                }
            }
        }
        let v = sa.get(i)?;
        if v > I::one() {
            let u = (v.to_u64() - 2) as usize;
            let is_l = unsafe { ((*ls.words.get_unchecked(u >> 6) >> (u & 63)) & 1u64) == 0 };
            if is_l {
                let c = s.get(u).to_usize();
                let pos = buf[c].to_usize();
                debug_assert!(pos < n);
                sa.set(pos, I::from_u64(v.to_u64() - 1))?;
                buf[c] = I::from_usize(pos + 1);
            }
        }
    }
    if profile {
        eprintln!(
            "      tail n={} L dt={:.3} rss={:.1} hwm={:.1}",
            n,
            t0.elapsed().as_secs_f64(),
            vm_rss_mib().unwrap_or(-1.0),
            vm_hwm_mib().unwrap_or(-1.0)
        );
    }
    let t1 = std::time::Instant::now();
    buf.copy_from_slice(sum_l);
    for i in (0..n).rev() {
        if i >= PF {
            if let Some(vf) = sa.peek(i - PF) {
                if vf > I::one() {
                    let uf = (vf.to_u64() - 2) as usize;
                    s.prefetch(uf);
                    prefetch_ls_word(ls, uf);
                }
            }
        }
        let v = sa.get(i)?;
        if v > I::one() {
            let u = (v.to_u64() - 2) as usize;
            let is_s = unsafe { ((*ls.words.get_unchecked(u >> 6) >> (u & 63)) & 1u64) != 0 };
            if is_s {
                let c = s.get(u).to_usize();
                let bucket = c + 1;
                let pos = buf[bucket].to_usize() - 1;
                buf[bucket] = I::from_usize(pos);
                debug_assert!(pos < n);
                sa.set(pos, I::from_u64(v.to_u64() - 1))?;
            }
        }
    }
    if profile {
        eprintln!(
            "      tail n={} S dt={:.3} rss={:.1} hwm={:.1}",
            n,
            t1.elapsed().as_secs_f64(),
            vm_rss_mib().unwrap_or(-1.0),
            vm_hwm_mib().unwrap_or(-1.0)
        );
    }
    Ok(())
}

fn induce_store_text_order<I: Idx, S: SeqAccess<Sym = I>>(
    s: &S,
    n: usize,
    ls: &PackedBits,
    lms_bits: &PackedBits,
    sum_l: &[I],
    sum_s: &[I],
    sa: &mut SaStore<I>,
) -> io::Result<()> {
    let mut buf = try_zeroed_idx::<I>(sum_l.len(), "bucket cursor")?;
    buf.copy_from_slice(sum_s);
    for d in lms_bits.ones(n) {
        let c = s.get(d).to_usize();
        let pos = buf[c].to_usize();
        debug_assert!(pos < n);
        sa.set(pos, I::from_usize(d + 1))?;
        buf[c] = I::from_usize(pos + 1);
    }
    induce_store_tail(s, n, ls, sum_l, &mut buf, sa)
}

fn build_select_index<I: Idx>(lms_pre: &[I], lms_count: usize) -> io::Result<Vec<usize>> {
    let nblocks = (lms_count + 63) / 64;
    let mut sel = Vec::new();
    sel.try_reserve_exact(nblocks).map_err(|e| {
        io::Error::new(
            io::ErrorKind::OutOfMemory,
            format!("failed to allocate LMS select index: {}", e),
        )
    })?;
    let mut w = 0usize;
    for rb in 0..nblocks {
        let target = rb * 64;
        while lms_pre[w + 1].to_usize() <= target {
            w += 1;
        }
        sel.push(w);
    }
    Ok(sel)
}

fn select_lms_position<I: Idx>(
    ls_words: &[u64],
    lms_pre: &[I],
    sel_word: &[usize],
    r: usize,
) -> usize {
    let rb = r >> 6;
    let mut w = unsafe { *sel_word.get_unchecked(rb) };
    let mut k = r - unsafe { lms_pre.get_unchecked(w) }.to_usize();
    loop {
        let start = unsafe { lms_pre.get_unchecked(w) }.to_usize();
        let cnt = unsafe { lms_pre.get_unchecked(w + 1) }.to_usize() - start;
        if k < cnt {
            // Reconstruct the LMS bit word from the packed S-type flags:
            // LMS = S & !(S << 1), with bit 0 excluded.
            let cur = unsafe { *ls_words.get_unchecked(w) };
            let prev_high = if w == 0 {
                0
            } else {
                unsafe { *ls_words.get_unchecked(w - 1) >> 63 }
            };
            let shifted = (cur << 1) | prev_high;
            let mut word = cur & !shifted;
            if w == 0 {
                word &= !1u64;
            }
            let mut kk = k;
            while kk > 0 {
                word &= word - 1;
                kk -= 1;
            }
            let bit = word.trailing_zeros() as usize;
            return (w << 6) + bit;
        }
        k -= cnt;
        w += 1;
    }
}

#[inline]
fn lms_substrings_equal<I: Idx, S: SeqAccess<Sym = I>>(
    s: &S,
    ls: &PackedBits,
    lms_bits: &PackedBits,
    n: usize,
    l: usize,
    r: usize,
) -> bool {
    let end_l = next_lms(lms_bits, n, l);
    let end_r = next_lms(lms_bits, n, r);
    if end_l - l != end_r - r {
        return false;
    }
    let mut li = l;
    let mut ri = r;
    while li < end_l {
        if s.get(li) != s.get(ri) || ls.get(li) != ls.get(ri) {
            return false;
        }
        li += 1;
        ri += 1;
    }
    true
}

#[derive(Clone, Copy)]
struct RecPtr<T>(*mut T);
unsafe impl<T> Send for RecPtr<T> {}
unsafe impl<T> Sync for RecPtr<T> {}

struct NameChunkRes {
    first_pos: usize,
    last_pos: usize,
    count: usize,
    local_upper: usize,
}

#[allow(clippy::too_many_arguments)]
fn name_chunk<I: Idx, S: SeqAccess<Sym = I>>(
    s: &S,
    n: usize,
    ls: &PackedBits,
    lms_bits: &PackedBits,
    lms_pre: &[I],
    source: SaSource<'_, I>,
    start: usize,
    end: usize,
    chunk_id: usize,
    loc_bits: usize,
    rec_ptr: RecPtr<I>,
    buf: &mut [I],
) -> io::Result<NameChunkRes> {
    let mut first_pos = 0usize;
    let mut last_pos = 0usize;
    let mut prev_pos = 0usize;
    let mut count = 0usize;
    let mut local_upper = 0usize;
    scan_sa_range(source, start, end, buf, |v| {
        if v == I::zero() {
            return;
        }
        let p = (v.to_u64() - 1) as usize;
        if !lms_bits.get(p) {
            return;
        }
        let rank = (lms_rank(lms_bits, lms_pre, p).to_u64() - 1) as usize;
        if count == 0 {
            first_pos = p;
            local_upper = 0;
            unsafe {
                *rec_ptr.0.add(rank) = I::from_u64((chunk_id as u64) << loc_bits);
            }
        } else {
            if !lms_substrings_equal(s, ls, lms_bits, n, prev_pos, p) {
                local_upper += 1;
            }
            unsafe {
                *rec_ptr.0.add(rank) = I::from_u64(((chunk_id as u64) << loc_bits) | local_upper as u64);
            }
        }
        prev_pos = p;
        last_pos = p;
        count += 1;
    })?;
    Ok(NameChunkRes {
        first_pos,
        last_pos,
        count,
        local_upper,
    })
}

/// Parallel LMS naming.  Each thread scans one contiguous SA chunk and
/// writes chunk-local names (tagged with the chunk id) into `rec_s`.  A short
/// sequential boundary pass resolves cross-chunk comparisons and the base
/// offset of every chunk, then a sequential sweep over `rec_s` adds the base
/// offsets.  Returns `None` when the caller should use the sequential loop.
fn name_lms_parallel<I: Idx, S: SeqAccess<Sym = I> + Sync>(
    s: &S,
    n: usize,
    sa: &mut SaStore<I>,
    ls: &PackedBits,
    lms_bits: &PackedBits,
    lms_pre: &[I],
    lms_count: usize,
) -> io::Result<Option<(Vec<I>, usize)>> {
    let threads = worker_count();
    if threads <= 1 || n < PAR_MIN_PAR || lms_count == 0 {
        return Ok(None);
    }
    let chunk_len = n.div_ceil(threads);
    if chunk_len == 0 {
        return Ok(None);
    }
    let nchunks = n.div_ceil(chunk_len);
    let mut id_bits = 0usize;
    let mut cap = 1usize;
    while cap < threads {
        cap <<= 1;
        id_bits += 1;
    }
    if id_bits == 0 || nchunks > (1usize << id_bits) {
        return Ok(None);
    }
    if id_bits >= I::BITS as usize {
        return Ok(None);
    }
    let loc_bits = I::BITS as usize - id_bits;
    let max_local = (1u64 << loc_bits) - 1;
    if chunk_len as u64 > max_local {
        return Ok(None);
    }
    sa.flush_dirty()?;
    let source = sa.read_source();
    let mut rec_s = try_zeroed_idx::<I>(lms_count, "LMS names")?;
    let rec_ptr = RecPtr(rec_s.as_mut_ptr());
    const BLOCK: usize = 8192;
    let disk = matches!(source, SaSource::Disk { .. });
    let results: Vec<NameChunkRes> = if disk {
        std::thread::scope(|scope| -> io::Result<Vec<NameChunkRes>> {
            let mut handles = Vec::with_capacity(nchunks);
            for ci in 0..nchunks {
                let start = ci * chunk_len;
                let end = ((ci + 1) * chunk_len).min(n);
                handles.push(scope.spawn(move || -> io::Result<NameChunkRes> {
                    let mut buf = [I::zero(); BLOCK];
                    name_chunk(
                        s, n, ls, lms_bits, lms_pre, source, start, end, ci, loc_bits, rec_ptr,
                        &mut buf,
                    )
                }));
            }
            let mut results = Vec::with_capacity(nchunks);
            for h in handles {
                results.push(
                    h.join()
                        .map_err(|_| io::Error::other("naming worker panicked"))??,
                );
            }
            Ok(results)
        })?
    } else {
        std::thread::scope(|scope| -> io::Result<Vec<NameChunkRes>> {
            let mut handles = Vec::with_capacity(nchunks);
            for ci in 0..nchunks {
                let start = ci * chunk_len;
                let end = ((ci + 1) * chunk_len).min(n);
                handles.push(scope.spawn(move || -> io::Result<NameChunkRes> {
                    let mut none: [I; 0] = [];
                    name_chunk(
                        s, n, ls, lms_bits, lms_pre, source, start, end, ci, loc_bits, rec_ptr,
                        &mut none,
                    )
                }));
            }
            let mut results = Vec::with_capacity(nchunks);
            for h in handles {
                results.push(
                    h.join()
                        .map_err(|_| io::Error::other("naming worker panicked"))??,
                );
            }
            Ok(results)
        })?
    };
    let mut bases = vec![0usize; nchunks];
    let mut have_prev = false;
    let mut prev_last = 0usize;
    let mut last_name = 0usize;
    for c in 0..nchunks {
        let r = &results[c];
        if r.count == 0 {
            continue;
        }
        let base = if !have_prev {
            0
        } else {
            let diff = if lms_substrings_equal(s, ls, lms_bits, n, prev_last, r.first_pos) {
                0
            } else {
                1
            };
            last_name + diff
        };
        bases[c] = base;
        last_name = base + r.local_upper;
        prev_last = r.last_pos;
        have_prev = true;
    }
    let rec_upper = last_name;
    let mask = (1u64 << loc_bits) - 1;
    for v in rec_s.iter_mut() {
        let x = v.to_u64();
        let id = (x >> loc_bits) as usize;
        let local = (x & mask) as usize;
        *v = I::from_usize(bases[id] + local);
    }
    Ok(Some((rec_s, rec_upper)))
}

fn induce_store_sorted_seeds<I: Idx, S: SeqAccess<Sym = I> + Sync>(
    s: &S,
    n: usize,
    ls: &PackedBits,
    sum_l: &[I],
    sum_s: &mut [I],
    sa: &mut SaStore<I>,
    rec_sa: &mut SaStore<I>,
    lms_count: usize,
    ls_words: &[u64],
    lms_pre: &[I],
    sel_word: &[usize],
) -> io::Result<()> {
    let t_seed = std::time::Instant::now();
    // `sum_s` is no longer needed by the caller after seeding starts; use it
    // directly as the per-symbol bucket cursor array to avoid allocating a
    // second (upper+2)-sized vector at the final memory peak.
    let buf = sum_s;
    let threads = worker_count();
    if threads > 1 && lms_count >= (1 << 18) {
        // Pipeline the random select/text lookups into helper producer
        // threads while the calling thread performs the order-sensitive
        // bucket scatter.  Producers only compute LMS positions from
        // read-only inputs, so the final placement order is identical to the
        // sequential loop for any thread count.
        rec_sa.flush_dirty()?;
        let source = rec_sa.read_source();
        const CHUNK: usize = 1 << 14;
        let producers = threads - 1;
        let nchunks = lms_count.div_ceil(CHUNK);
        std::thread::scope(|scope| -> io::Result<()> {
            let mut rxs = Vec::with_capacity(producers);
            let mut recy_txs = Vec::with_capacity(producers);
            let mut handles = Vec::with_capacity(producers);
            for p in 0..producers {
                let (tx, rx) = mpsc::sync_channel::<io::Result<Vec<I>>>(2);
                let (rtx, rrx) = mpsc::channel::<Vec<I>>();
                // Allocate the two initial buffers per producer on the main
                // thread so worker threads never create malloc arenas.
                let mut fresh: Vec<Vec<I>> = Vec::with_capacity(2);
                for _ in 0..2 {
                    fresh.push(
                        try_alloc_vec::<I>(CHUNK.min(lms_count), "seed worker buffer").map_err(
                            |e| {
                                io::Error::new(
                                    io::ErrorKind::OutOfMemory,
                                    format!("failed to allocate seed worker buffers: {}", e),
                                )
                            },
                        )?,
                    );
                }
                fresh.reverse();
                rxs.push(rx);
                recy_txs.push(rtx);
                handles.push(scope.spawn(move || -> io::Result<()> {
                    let mut c = p;
                    let mut run_res: io::Result<()> = Ok(());
                    while c < nchunks {
                        let start = c * CHUNK;
                        let end = (start + CHUNK).min(lms_count);
                        let len = end - start;
                        let mut dvec = match fresh.pop() {
                            Some(mut v) => {
                                v.truncate(len);
                                v
                            }
                            None => match rrx.recv() {
                                Ok(mut v) => {
                                    v.resize(len, I::zero());
                                    v
                                }
                                Err(_) => break,
                            },
                        };
                        if let Err(e) = read_sa_range(source, start, &mut dvec) {
                            run_res = Err(e);
                            break;
                        }
                        for j in 0..len {
                            let v = dvec[j];
                            let d = select_lms_position(
                                ls_words, lms_pre, sel_word, (v.to_u64() - 1) as usize,
                            );
                            dvec[j] = I::from_usize(d);
                        }
                        if tx.send(Ok(dvec)).is_err() {
                            break;
                        }
                        c += producers;
                    }
                    if let Err(e) = &run_res {
                        let _ = tx.send(Err(io::Error::new(e.kind(), e.to_string())));
                    }
                    run_res
                }));
            }
            const PF: usize = 32;
            for c in 0..nchunks {
                let p = c % producers;
                let start = c * CHUNK;
                let end = (start + CHUNK).min(lms_count);
                let len = end - start;
                let dvec = match rxs[p].recv() {
                    Ok(Ok(v)) => v,
                    Ok(Err(e)) => return Err(e),
                    Err(_) => return Err(io::Error::other("seed worker stopped")),
                };
                debug_assert_eq!(dvec.len(), len);
                for j in 0..len {
                    if j + PF < len {
                        s.prefetch(dvec[j + PF].to_usize());
                    }
                    let d = dvec[j].to_usize();
                    let sym = s.get(d).to_usize();
                    let pos = buf[sym].to_usize();
                    debug_assert!(pos < n);
                    sa.set(pos, I::from_usize(d + 1))?;
                    buf[sym] = I::from_usize(pos + 1);
                }
                let _ = recy_txs[p].send(dvec);
            }
            for h in handles {
                h.join()
                    .map_err(|_| io::Error::other("seed worker panicked"))??;
            }
            Ok(())
        })?;
    } else {
        // Computing the text positions of LMS names is random w.r.t. the text
        // and is followed by a random byte access into the original collection.
        // Pipeline the mapping/select and prefetch the text byte a few dozen
        // entries ahead so the latency is hidden.
        const PF: usize = 32;
        let mut ring = [I::zero(); PF];
        let pre = PF.min(lms_count);
        for idx in 0..pre {
            let v = rec_sa.get(idx)?;
            debug_assert!(v.to_u64() >= 1 && v.to_usize() <= lms_count);
            let d = select_lms_position(ls_words, lms_pre, sel_word, (v.to_u64() - 1) as usize);
            ring[idx & (PF - 1)] = I::from_usize(d);
            s.prefetch(d);
        }
        for idx in 0..lms_count {
            let d = ring[idx & (PF - 1)].to_usize();
            if idx + PF < lms_count {
                let j = idx + PF;
                let v = rec_sa.get(j)?;
                debug_assert!(v.to_u64() >= 1 && v.to_usize() <= lms_count);
                let dj = select_lms_position(ls_words, lms_pre, sel_word, (v.to_u64() - 1) as usize);
                ring[j & (PF - 1)] = I::from_usize(dj);
                s.prefetch(dj);
            }
            let c = s.get(d).to_usize();
            let pos = buf[c].to_usize();
            debug_assert!(pos < n);
            sa.set(pos, I::from_usize(d + 1))?;
            buf[c] = I::from_usize(pos + 1);
        }
    }
    if std::env::var_os("GRLBWT_PROFILE").is_some() {
        eprintln!(
            "      seeds n={} m={} dt={:.3} rss={:.1} hwm={:.1}",
            n,
            lms_count,
            t_seed.elapsed().as_secs_f64(),
            vm_rss_mib().unwrap_or(-1.0),
            vm_hwm_mib().unwrap_or(-1.0)
        );
    }
    induce_store_tail(s, n, ls, sum_l, buf, sa)
}

fn make_inverted_sa<I: Idx>(rec_s: &[I], temp: &TempCtx) -> io::Result<SaStore<I>> {
    let m = rec_s.len();
    let mut out = try_zeroed_idx::<I>(m, "inverted suffix array")?;
    for (idx, &name) in rec_s.iter().enumerate() {
        out[name.to_usize()] = I::from_usize(idx + 1);
    }
    if !temp.force_mem_sa && (temp.force_disk || m >= DISK_SA_THRESHOLD) {
        let mut store = SaStore::Disk(DiskSa::new(m, temp)?);
        for (i, &v) in out.iter().enumerate() {
            store.set(i, v)?;
        }
        Ok(store)
    } else {
        Ok(SaStore::Mem(out))
    }
}

fn build_ls_lms<I: Idx, S: SeqAccess<Sym = I> + Sync>(
    s: &S,
    n: usize,
) -> io::Result<(PackedBits, PackedBits, Vec<I>, usize)> {
    let words_len = (n + 63) / 64;
    let threads = if n >= PAR_MIN_PAR { worker_count() } else { 1 };
    if threads > 1 && words_len >= threads * 2 {
        let chunk_words = words_len.div_ceil(threads);
        let nchunks = words_len.div_ceil(chunk_words);
        let mut ls_words = try_zeroed_idx::<u64>(words_len, "S/L type flags")?;

        #[derive(Clone, Copy)]
        struct ChunkMeta {
            end: usize,
            start_flag: bool,
            transparent: bool,
            trailing: usize,
        }

        let metas: Vec<ChunkMeta> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(nchunks);
            for (ci, ws) in ls_words.chunks_mut(chunk_words).enumerate() {
                let w0 = ci * chunk_words;
                handles.push(scope.spawn(move || {
                    let start = w0 << 6;
                    let end = ((w0 + ws.len()) << 6).min(n);
                    let mut next_s = false;
                    let mut right_sym = if end >= n { s.get(n - 1) } else { s.get(end) };
                    let first_sym = s.get(start);
                    let boundary_sym = if end < n { s.get(end) } else { I::zero() };
                    let mut all_same = true;
                    let mut trail = end < n;
                    let mut trailing = 0usize;
                    for (wi, slot) in ws.iter_mut().enumerate().rev() {
                        let w = w0 + wi;
                        let wstart = w << 6;
                        let wend = ((w + 1) << 6).min(n - 1);
                        let mut word = 0u64;
                        if wend > wstart {
                            let mut mask = 1u64 << (wend - wstart - 1);
                            for i in (wstart..wend).rev() {
                                let curr = s.get(i);
                                if curr != first_sym {
                                    all_same = false;
                                }
                                if trail {
                                    if curr == boundary_sym {
                                        trailing += 1;
                                    } else {
                                        trail = false;
                                    }
                                }
                                let is_s = if curr == right_sym {
                                    next_s
                                } else {
                                    curr < right_sym
                                };
                                if is_s {
                                    word |= mask;
                                }
                                mask >>= 1;
                                next_s = is_s;
                                right_sym = curr;
                            }
                        }
                        *slot = word;
                    }
                    let start_flag = (ws[0] & 1) != 0;
                    ChunkMeta {
                        end,
                        start_flag,
                        transparent: end < n && all_same && first_sym == boundary_sym,
                        trailing,
                    }
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("flags worker panicked"))
                .collect()
        });

        // Resolve the S/L flag at chunk boundaries from right to left.  A
        // dependency crosses a chunk edge only when the whole chunk is one
        // run of the boundary symbol.
        let mut ls_starts = vec![false; nchunks];
        for c in (0..nchunks).rev() {
            ls_starts[c] = if c + 1 == nchunks {
                metas[c].start_flag
            } else if metas[c].transparent {
                ls_starts[c + 1]
            } else {
                metas[c].start_flag
            };
        }

        // Patch trailing equal-symbol runs whose boundary bit was assumed
        // false during the first pass.
        for (c, ws) in ls_words.chunks_mut(chunk_words).enumerate() {
            let m = &metas[c];
            if m.end < n && m.trailing > 0 && ls_starts[c + 1] {
                let w0 = c * chunk_words;
                let mut p = m.end - m.trailing;
                let pe = m.end;
                while p < pe {
                    let w = p >> 6;
                    let bit = p & 63;
                    let take = (64 - bit).min(pe - p);
                    let mask = if take == 64 {
                        u64::MAX
                    } else {
                        ((1u64 << take) - 1) << bit
                    };
                    ws[w - w0] |= mask;
                    p += take;
                }
            }
        }
        let ls = PackedBits { words: ls_words };

        // LMS bitvector and per-chunk counts in parallel over words.
        let mut lms_words = try_zeroed_idx::<u64>(words_len, "LMS flags")?;
        let mut chunk_totals = vec![0usize; nchunks];
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(nchunks);
            for (ci, ws) in lms_words.chunks_mut(chunk_words).enumerate() {
                let w0 = ci * chunk_words;
                let ls_ref = &ls.words;
                handles.push(scope.spawn(move || {
                    let mut total = 0usize;
                    for (wi, slot) in ws.iter_mut().enumerate() {
                        let w = w0 + wi;
                        let cur = ls_ref[w];
                        let prev_high = if w == 0 { 0 } else { ls_ref[w - 1] >> 63 };
                        let shifted = (cur << 1) | prev_high;
                        let mut lw = cur & !shifted;
                        if w == 0 {
                            lw &= !1u64;
                        }
                        if w == words_len - 1 && (n & 63) != 0 {
                            lw &= (1u64 << (n & 63)) - 1;
                        }
                        *slot = lw;
                        total += lw.count_ones() as usize;
                    }
                    total
                }));
            }
            for (ci, h) in handles.into_iter().enumerate() {
                chunk_totals[ci] = h.join().expect("flags worker panicked");
            }
        });
        let mut lms_count = 0usize;
        let mut bases = vec![0usize; nchunks];
        for c in 0..nchunks {
            bases[c] = lms_count;
            lms_count += chunk_totals[c];
        }
        let mut lms_pre = try_zeroed_idx::<I>(words_len + 1, "LMS prefix ranks")?;
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(nchunks);
            for (ci, pre) in lms_pre[..words_len].chunks_mut(chunk_words).enumerate() {
                let w0 = ci * chunk_words;
                let words = &lms_words[w0..w0 + pre.len()];
                let base = bases[ci];
                handles.push(scope.spawn(move || {
                    let mut acc = base;
                    for (slot, &w) in pre.iter_mut().zip(words.iter()) {
                        *slot = I::from_usize(acc);
                        acc += w.count_ones() as usize;
                    }
                }));
            }
            for h in handles {
                h.join().expect("flags worker panicked");
            }
        });
        lms_pre[words_len] = I::from_usize(lms_count);
        let lms_bits = PackedBits { words: lms_words };
        return Ok((ls, lms_bits, lms_pre, lms_count));
    }

    // Sequential path (also used for small inputs).
    // Packed S-type flags.  Cache the right neighbour symbol while moving
    // right-to-left so each text symbol is read once for this pass.
    let mut ls_words = try_zeroed_idx::<u64>(words_len, "S/L type flags")?;
    let mut next_s = false; // ls[n - 1] is L-type
    let mut right_sym = s.get(n - 1);
    for w in (0..words_len).rev() {
        let start = w << 6;
        let end = ((w + 1) << 6).min(n - 1);
        let mut word = 0u64;
        if end > start {
            let mut mask = 1u64 << (end - start - 1);
            for i in (start..end).rev() {
                let curr = s.get(i);
                let is_s = if curr == right_sym {
                    next_s
                } else {
                    curr < right_sym
                };
                if is_s {
                    word |= mask;
                }
                mask >>= 1;
                next_s = is_s;
                right_sym = curr;
            }
        }
        ls_words[w] = word;
    }
    let ls = PackedBits { words: ls_words };

    // LMS positions via bit-parallel S/not-shifted-S.
    let mut lms_words = try_zeroed_idx::<u64>(words_len, "LMS flags")?;
    let mut lms_pre = Vec::new();
    lms_pre.try_reserve_exact(words_len + 1).map_err(|e| {
        io::Error::new(
            io::ErrorKind::OutOfMemory,
            format!("failed to allocate LMS prefix ranks: {}", e),
        )
    })?;
    let mut lms_count = 0usize;
    for w in 0..words_len {
        let cur = ls.words[w];
        let prev_high = if w == 0 { 0 } else { ls.words[w - 1] >> 63 };
        let shifted = (cur << 1) | prev_high;
        let mut lms_w = cur & !shifted;
        if w == 0 {
            lms_w &= !1u64;
        }
        if w == words_len - 1 && (n & 63) != 0 {
            lms_w &= (1u64 << (n & 63)) - 1;
        }
        lms_words[w] = lms_w;
        lms_pre.push(I::from_usize(lms_count));
        lms_count += lms_w.count_ones() as usize;
    }
    lms_pre.push(I::from_usize(lms_count));
    let lms_bits = PackedBits { words: lms_words };
    Ok((ls, lms_bits, lms_pre, lms_count))
}

fn build_buckets<I: Idx, S: SeqAccess<Sym = I> + Sync>(
    s: &S,
    n: usize,
    upper: usize,
    ls: &PackedBits,
) -> io::Result<(Vec<I>, Vec<I>)> {
    let syms = upper.checked_add(2).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "input alphabet too large"))?;
    let threads = if n >= PAR_MIN_PAR { worker_count() } else { 1 };
    if threads > 1 && syms > 0 {
        // Pack (L count, S count) in one u64 per symbol per thread.  A single
        // shared allocation is used (instead of per-thread Vecs) so the
        // memory is returned by the allocator as one large mapping when the
        // threads join, and the extra footprint is capped.
        const BUCKET_PAR_BUDGET: usize = 64 << 20;
        let bytes_per_thread = syms.saturating_mul(16);
        if bytes_per_thread > 0 {
            let t = threads.min(BUCKET_PAR_BUDGET / bytes_per_thread);
            // Keep the counting buffer above glibc's maximum dynamic mmap
            // threshold (32 MiB): freeing an mmap'd block at or below that
            // limit raises the threshold and makes freed working arrays
            // stick around in the heap.
            if t >= 2 && t.saturating_mul(bytes_per_thread) > (40 << 20) {
                let mut counts = try_alloc_vec::<(u64, u64)>(t.saturating_mul(syms), "bucket counters")?;
                let ranges: Vec<(usize, usize)> = (0..t)
                    .map(|ti| ((n * ti) / t, (n * (ti + 1)) / t))
                    .collect();
                std::thread::scope(|scope| {
                    for (ci, &(a, b)) in counts.chunks_mut(syms).zip(ranges.iter()) {
                        scope.spawn(move || {
                            for i in a..b {
                                let c = s.get(i).to_usize();
                                if !ls.get(i) {
                                    ci[c].1 += 1;
                                } else {
                                    ci[c].0 += 1;
                                }
                            }
                        });
                    }
                });
                let mut sum_l = try_zeroed_idx::<I>(syms, "bucket sums")?;
                let mut sum_s = try_zeroed_idx::<I>(syms, "bucket sums")?;
                for ti in 0..t {
                    let cnt = &counts[ti * syms..(ti + 1) * syms];
                    for c in 0..=upper {
                        let (lc, sc) = cnt[c];
                        sum_s[c] = I::from_u64(sum_s[c].to_u64() + sc);
                        sum_l[c + 1] = I::from_u64(sum_l[c + 1].to_u64() + lc);
                    }
                }
                drop(counts);
                for i in 0..=upper {
                    sum_s[i] = I::from_u64(sum_s[i].to_u64() + sum_l[i].to_u64());
                    if i < upper {
                        sum_l[i + 1] = I::from_u64(sum_l[i + 1].to_u64() + sum_s[i].to_u64());
                    }
                }
                return Ok((sum_l, sum_s));
            }
        }
    }
    let mut sum_l = try_zeroed_idx::<I>(syms, "bucket sums")?;
    let mut sum_s = try_zeroed_idx::<I>(syms, "bucket sums")?;
    for i in 0..n {
        let c = s.get(i).to_usize();
        if !ls.get(i) {
            sum_s[c] = I::from_u64(sum_s[c].to_u64() + 1);
        } else {
            sum_l[c + 1] = I::from_u64(sum_l[c + 1].to_u64() + 1);
        }
    }
    for i in 0..=upper {
        sum_s[i] = I::from_u64(sum_s[i].to_u64() + sum_l[i].to_u64());
        if i < upper {
            sum_l[i + 1] = I::from_u64(sum_l[i + 1].to_u64() + sum_s[i].to_u64());
        }
    }
    Ok((sum_l, sum_s))
}
fn vm_hwm_mib() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb: f64 = rest.trim().trim_end_matches(" kB").trim().parse().ok()?;
            return Some(kb / 1024.0);
        }
    }
    None
}

fn vm_rss_mib() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: f64 = rest.trim().trim_end_matches(" kB").trim().parse().ok()?;
            return Some(kb / 1024.0);
        }
    }
    None
}

fn sa_is_large<I: Idx, S: SeqAccess<Sym = I> + Sync>(
    s: &mut S,
    n: usize,
    upper: usize,
    temp: &TempCtx,
) -> io::Result<SaStore<I>> {
    let profile = std::env::var_os("GRLBWT_PROFILE").is_some();
    let t_all = std::time::Instant::now();
    let mut last_t = t_all;
    let mut mark = |label: &str| {
        if profile {
            let now = std::time::Instant::now();
            eprintln!(
                "  large {}: n={} upper={} dt={:.3} rss={:.1}MiB hwm={:.1}MiB",
                label,
                n,
                upper,
                (now - last_t).as_secs_f64(),
                vm_rss_mib().unwrap_or(-1.0),
                vm_hwm_mib().unwrap_or(-1.0)
            );
            last_t = now;
        }
    };
    if n == 0 {
        return Ok(SaStore::Mem(Vec::new()));
    }
    if n == 1 {
        return Ok(SaStore::Mem(vec![I::one()]));
    }
    if n == 2 {
        let v = if s.get(0) < s.get(1) {
            vec![I::one(), I::from_u64(2)]
        } else {
            vec![I::from_u64(2), I::one()]
        };
        return Ok(SaStore::Mem(v));
    }
    if I::BITS == 32 {
        debug_assert!(n <= u32::MAX as usize);
    }

    let (ls, lms_bits, lms_pre, lms_count) = build_ls_lms::<I, _>(s, n)?;
    mark(&format!("flags m={}", lms_count));

    let (sum_l, sum_s) = build_buckets::<I, _>(s, n, upper, &ls)?;
    mark("buckets");

    let mut sa = SaStore::new_zeroed(n, temp)?;
    induce_store_text_order(s, n, &ls, &lms_bits, &sum_l, &sum_s, &mut sa)?;
    mark("initial induce");

    // Name LMS substrings in suffix-array order.
    let mut rec_s = Vec::new();
    let mut rec_upper = 0usize;
    if lms_count > 0 {
        if let Some((rs, ru)) =
            name_lms_parallel::<I, _>(s, n, &mut sa, &ls, &lms_bits, &lms_pre, lms_count)?
        {
            rec_s = rs;
            rec_upper = ru;
        } else {
            rec_s = try_zeroed_idx::<I>(lms_count, "LMS names")?;
            let mut prev_pos = 0usize;
            let mut seen = 0usize;
            const PF: usize = 64;
            let lms_words_ptr = lms_bits.words.as_ptr();
            let lms_pre_ptr = lms_pre.as_ptr();
            for i in 0..n {
                if i + PF < n {
                    if let Some(vf) = sa.peek(i + PF) {
                        if vf > I::one() {
                            let pf = (vf.to_u64() - 1) as usize;
                            unsafe {
                                prefetch_read(lms_words_ptr.add(pf >> 6));
                                prefetch_read(lms_pre_ptr.add(pf >> 6));
                            }
                        }
                    }
                }
                let v = sa.get(i)?;
                if v == I::zero() {
                    continue;
                }
                let p = (v.to_u64() - 1) as usize;
                if !lms_bits.get(p) {
                    continue;
                }
                let rank = (lms_rank(&lms_bits, &lms_pre, p).to_u64() - 1) as usize;
                if seen == 0 {
                    rec_s[rank] = I::zero();
                } else {
                    if !lms_substrings_equal(s, &ls, &lms_bits, n, prev_pos, p) {
                        rec_upper += 1;
                    }
                    rec_s[rank] = I::from_u64(rec_upper as u64);
                }
                prev_pos = p;
                seen += 1;
            }
            debug_assert_eq!(seen, lms_count);
        }
    }
    mark("naming");

    if lms_count > 0 {
        // The initial suffix array is no longer needed during the recursive
        // call; release its file/cache before descending.
        drop(sa);

        // Release the outer text and the SA-IS work vectors before the
        // recursive LMS sort.  They are rebuilt after the recursion; this
        // keeps the recursive SA in memory without exceeding the memory
        // budget of the final BWT construction.
        let rebuild_ws = n >= REBUILD_WORKSPACE_THRESHOLD || temp.force_disk;
        let mut ls = ls;
        let mut lms_bits = Some(lms_bits);
        let mut lms_pre = lms_pre;
        let mut sum_l = sum_l;
        let mut sum_s = sum_s;
        if rebuild_ws {
            // Releasing the allocations here (rather than just clearing)
            // keeps the recursive call's memory footprint bounded.
            ls = PackedBits { words: Vec::new() };
            lms_bits = None; // release before recursion
            lms_pre = Vec::new();
            sum_l = Vec::new();
            sum_s = Vec::new();
        }
        s.release_for_recursion();
        if profile {
            eprintln!(
                "  large recurse m={} rec_upper={} rss={:.1} hwm={:.1}",
                lms_count,
                rec_upper,
                vm_rss_mib().unwrap_or(-1.0),
                vm_hwm_mib().unwrap_or(-1.0)
            );
        }
        let rec_res = if rec_upper + 1 == lms_count {
            make_inverted_sa::<I>(&rec_s, temp)
        } else {
            let mut rec_seq = SliceSeq { data: &rec_s };
            sa_is_large::<I, _>(&mut rec_seq, lms_count, rec_upper, temp)
        };
        drop(rec_s);
        // If the recursive call returned a large in-memory SA, spill it to
        // the temporary file now (parent only scans it sequentially), so the
        // restore-after-recursion does not overlap two multi-hundred-MB
        // allocations.
        let mut rec_sa = finalize_sa_store(rec_res?, temp)?;
        s.restore_after_recursion()?;

        if rebuild_ws {
            let (nls, nlms, npre, lms_count2) = build_ls_lms::<I, _>(s, n)?;
            let (nsl, nss) = build_buckets::<I, _>(s, n, upper, &nls)?;
            debug_assert_eq!(lms_count, lms_count2);
            ls = nls;
            // The rebuilt LMS bitvector is never read again (selection works
            // off `ls`); release it right away.
            drop(nlms);
            lms_pre = npre;
            sum_l = nsl;
            sum_s = nss;
        }
        mark("restore");

        // The LMS bitvector is no longer needed once the final seeding
        // starts: select reconstructs the needed LMS word directly from the
        // S-type bitvector (`ls`).  Releasing it here lowers the final-stage
        // peak without an extra array.
        drop(lms_bits.take());
        let sel_word = build_select_index::<I>(&lms_pre, lms_count)?;
        let mut final_sa = SaStore::new_zeroed(n, temp)?;
        induce_store_sorted_seeds::<I, _>(
            s,
            n,
            &ls,
            &sum_l,
            &mut sum_s,
            &mut final_sa,
            &mut rec_sa,
            lms_count,
            &ls.words,
            &lms_pre,
            &sel_word,
        )?;
        drop(rec_sa);
        drop(sel_word);
        mark("final induce");
        if profile {
            eprintln!("  large total {:.3}", t_all.elapsed().as_secs_f64());
        }
        finalize_sa_store(final_sa, temp)
    } else {
        finalize_sa_store(sa, temp)
    }
}

/// Kind of alphabet requested by the command line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellWidth {
    One = 1,
    Two = 2,
    Four = 4,
    Eight = 8,
}

#[derive(Clone, Debug)]
pub struct CollectionStats {
    pub values: Vec<u64>,
    pub sep: u64,
    pub min_sym: u64,
    pub max_sym: u64,
    pub n_syms: usize,
    pub n_strings: usize,
    pub max_sym_freq: usize,
    /// Positions (indices) of separator symbols in the input.
    pub sep_positions: Vec<usize>,
}

pub fn read_collection(path: &str, width: CellWidth) -> Result<CollectionStats, String> {
    preflight_input(path, width)?;
    let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
    let limit = if meta.is_file() {
        None
    } else {
        mem_available_bytes().map(|a| (a / 24).max(1))
    };
    let file = File::open(path).map_err(|e| e.to_string())?;
    let data = read_file_bytes_parallel(&file, limit).map_err(|e| e.to_string())?;
    let w = width as usize;
    if data.len() < w {
        return Err("Error: the file is ill formed".to_string());
    }
    // collection_stats reads the separator from the last `w` bytes of the
    // file, then reads complete symbols from the beginning.
    let mut sep = 0u64;
    let tail = &data[data.len() - w..];
    for k in 0..w {
        sep |= (tail[k] as u64) << (8 * k);
    }
    let n_syms = data.len() / w;
    if n_syms == 0 {
        return Err("Error: the file is ill formed".to_string());
    }
    let mut values: Vec<u64> = Vec::new();
    values.try_reserve_exact(n_syms).map_err(|e| {
        format!(
            "Error: cannot allocate memory for {} input symbols: {}",
            n_syms, e
        )
    })?;
    for i in 0..n_syms {
        let off = i * w;
        let mut v = 0u64;
        for k in 0..w {
            v |= (data[off + k] as u64) << (8 * k);
        }
        values.push(v);
    }
    let last_read = values[n_syms - 1];
    let mut min_sym = u64::MAX;
    let mut max_sym = 0u64;
    let mut freq = [0usize; 256];
    let mut sep_count = 0usize;
    for &v in values.iter() {
        if v == sep {
            sep_count += 1;
        }
        if v < min_sym {
            min_sym = v;
        }
        if v > max_sym {
            max_sym = v;
        }
        if w == 1 {
            freq[v as usize] += 1;
        }
    }
    let valid = sep == min_sym && last_read == sep;
    if !valid {
        return Err("Error: the file is ill formed".to_string());
    }
    let mut sep_positions: Vec<usize> = Vec::new();
    sep_positions.try_reserve_exact(sep_count).map_err(|e| {
        format!(
            "Error: cannot allocate memory for {} separator positions: {}",
            sep_count, e
        )
    })?;
    if sep_count > 0 {
        for (i, &v) in values.iter().enumerate() {
            if v == sep {
                sep_positions.push(i);
            }
        }
    }
    let max_sym_freq = if w == 1 {
        let mut mx = 0usize;
        for &f in &freq {
            if f > mx {
                mx = f;
            }
        }
        mx
    } else {
        n_syms
    };
    let n_strings = sep_positions.len();
    Ok(CollectionStats {
        values,
        sep,
        min_sym,
        max_sym,
        n_syms,
        n_strings,
        max_sym_freq,
        sep_positions,
    })
}

/// Compute the BCR BWT runs directly from the collection statistics.
///
/// The collection BWT is obtained by sorting every suffix of every string
/// (including its trailing separator), with equal suffixes ordered by string
/// number.  The preceding symbol (or the separator when the suffix starts a
/// string) is emitted for each suffix.
pub fn build_bcr_bwt_runs(stats: &CollectionStats) -> Vec<Run> {
    let n = stats.values.len();
    let sep = stats.sep;

    // Replace each string's shared separator with a distinct, ordered value
    // smaller than every real symbol: equal suffixes then tie-break by string
    // index, exactly as in the BCR BWT.
    let mut distinct_real: Vec<u64> = stats
        .values
        .iter()
        .copied()
        .filter(|&v| v != sep)
        .collect();
    distinct_real.sort_unstable();
    distinct_real.dedup();

    let n_strings = stats.n_strings;
    let mut seq = Vec::with_capacity(n);
    let mut next_sep_idx = 0usize;
    // Map real values to ranks.  Binary search is fine because the alphabet is
    // small for byte data and the number of distinct values is bounded by the
    // input size.
    for &v in stats.values.iter() {
        if v == sep {
            let sid = next_sep_idx;
            next_sep_idx += 1;
            seq.push(sid);
            // Marker for "this position is a separator"; actual predecessor
            // check uses values directly.
        } else {
            let r = distinct_real.binary_search(&v).unwrap();
            seq.push(n_strings + r);
        }
    }
    let upper = n_strings + distinct_real.len();
    let sa = suffix_array(&seq, upper);

    let mut runs: Vec<Run> = Vec::new();
    for &p in &sa {
        let sym = if p == 0 || stats.values[p - 1] == sep {
            sep
        } else {
            stats.values[p - 1]
        };
        if let Some(last) = runs.last_mut() {
            if last.sym == sym {
                last.len += 1;
                continue;
            }
        }
        runs.push(Run { sym, len: 1 });
    }
    runs
}

pub fn rl_bwt_dimensions(stats: &CollectionStats, runs: &[Run]) -> (usize, usize) {
    // The final dictionary's alphabet is max_symbol+1 (the symbol descriptor),
    // and grammar compression adds three reserved symbols.  The induced BWT
    // writer sizes symbols from that alphabet and lengths from the maximum
    // input-symbol frequency.
    let alphabet_after_grammar = stats.max_sym as usize + 4;
    let sb = bytes_for_bits(sym_width(alphabet_after_grammar as u64));
    let fb = bytes_for_bits(sym_width(stats.max_sym_freq as u64));
    // Defensive: make sure the widths can encode all actual runs.
    let mut sb2 = sb;
    for r in runs {
        loop {
            let cap = if sb2 >= 8 { u64::MAX } else { (1u64 << (sb2 * 8)) - 1 };
            if r.sym <= cap {
                break;
            }
            sb2 += 1;
        }
    }
    let mut fb2 = fb;
    for r in runs {
        loop {
            let cap = if fb2 >= 8 { u64::MAX } else { (1u64 << (fb2 * 8)) - 1 };
            if r.len <= cap {
                break;
            }
            fb2 += 1;
        }
    }
    (sb2, fb2.max(1))
}

pub fn build_rl_bwt(path: &str, width: CellWidth) -> Result<(CollectionStats, RlBwt), String> {
    let stats = read_collection(path, width)?;
    let runs = build_bcr_bwt_runs(&stats);
    let (sb, fb) = rl_bwt_dimensions(&stats, &runs);
    let bwt = RlBwt { sb, fb, runs };
    Ok((stats, bwt))
}


#[derive(Clone, Debug)]
pub struct BwtSummary {
    pub sb: usize,
    pub fb: usize,
    pub n_runs: usize,
    pub n_total: u64,
}

#[derive(Debug)]
pub enum BuildWriteError {
    Build(String),
    Write(io::Error),
}

/// Build the BCR BWT and write it directly to `out_path`.
///
/// For single-byte alphabets that fit in a compact SA-IS alphabet this uses
/// a streaming writer and the compact suffix-array implementation, avoiding
/// both the `u64` symbol vector and the materialized run vector.  Other
/// inputs use the fully general path and therefore retain identical behavior.
pub fn build_rl_bwt_write(
    path: &str,
    width: CellWidth,
    out_path: &str,
) -> Result<(CollectionStats, BwtSummary), BuildWriteError> {
    if width == CellWidth::One {
        let meta = std::fs::metadata(path)
            .map_err(|e| BuildWriteError::Build(format!("Error: cannot open input file {}: {}", path, e)))?;
        if use_external_byte_path(meta.len(), width, meta.is_file()) {
            preflight_external_input(path).map_err(BuildWriteError::Build)?;
            preflight_output_space(out_path).map_err(BuildWriteError::Build)?;
            return build_external_byte_rl_bwt(path, out_path);
        }
    }
    preflight_input(path, width).map_err(BuildWriteError::Build)?;
    preflight_output_space(out_path).map_err(BuildWriteError::Build)?;
    if width == CellWidth::One {
        if let Some(res) = try_build_compact_write(path, out_path)? {
            return Ok(res);
        }
    }
    let (stats, bwt) = build_rl_bwt(path, width).map_err(BuildWriteError::Build)?;
    let n_runs = bwt.runs.len();
    let n_total: u64 = bwt.runs.iter().map(|r| r.len).sum();
    bwt.write(out_path).map_err(BuildWriteError::Write)?;
    Ok((
        stats,
        BwtSummary {
            sb: bwt.sb,
            fb: bwt.fb,
            n_runs,
            n_total,
        },
    ))
}

/// Single pass over the input collecting (min byte, max byte, per-byte
/// frequencies, number of separator occurrences).  Parallelised over
/// contiguous chunks; all reductions are integer-exact so the result does
/// not depend on the thread count.
fn scan_stats(data: &[u8], sep: u8) -> (u8, u8, [usize; 256], usize) {
    let n = data.len();
    let threads = if n >= PAR_MIN_PAR { worker_count() } else { 1 };
    let scan_seq = |data: &[u8]| {
        let mut min_sym = 255u8;
        let mut max_sym = 0u8;
        let mut freq = [0usize; 256];
        let mut n_strings = 0usize;
        for &v in data {
            if v < min_sym {
                min_sym = v;
            }
            if v > max_sym {
                max_sym = v;
            }
            freq[v as usize] += 1;
            if v == sep {
                n_strings += 1;
            }
        }
        (min_sym, max_sym, freq, n_strings)
    };
    if threads <= 1 {
        return scan_seq(data);
    }
    let chunk = n.div_ceil(threads);
    let parts: Vec<(u8, u8, [usize; 256], usize)> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for chunk in data.chunks(chunk) {
            handles.push(scope.spawn(move || scan_seq(chunk)));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("stats worker panicked"))
            .collect()
    });
    let mut min_sym = 255u8;
    let mut max_sym = 0u8;
    let mut freq = [0usize; 256];
    let mut n_strings = 0usize;
    for (mn, mx, f, ns) in parts {
        if mn < min_sym {
            min_sym = mn;
        }
        if mx > max_sym {
            max_sym = mx;
        }
        for i in 0..256 {
            freq[i] += f[i];
        }
        n_strings += ns;
    }
    (min_sym, max_sym, freq, n_strings)
}

#[allow(clippy::too_many_arguments)]
fn build_byte_seq_large<I: Idx>(
    data: Vec<u8>,
    sep: u8,
    distinct_real: usize,
    rank8: [u8; 256],
    n_strings: usize,
    path: &str,
    n: usize,
    upper: usize,
    rev: &[u8],
    sb: usize,
    fb: usize,
    out_path: &str,
) -> Result<BwtSummary, BuildWriteError> {
    // The disk-backed SA may hold two index arrays simultaneously at the
    // final induction (the top-level SA and the recursive-LMS SA, whose
    // length is at most half of `n`).
    let sa_bytes = (n as u64)
        .checked_mul(I::BYTES as u64)
        .ok_or_else(|| BuildWriteError::Build("Error: input file is too large".to_string()))?;
    let need_temp = sa_bytes.saturating_add(sa_bytes / 2);
    let mut temp = TempCtx::new(need_temp)
        .map_err(|e| BuildWriteError::Build(format!("Error: {}", e)))?;
    temp.top_n = n;
    temp.prefix_elems = n_strings;
    let mut seq = ByteSeq::<I>::build(
        data,
        sep,
        distinct_real as u8,
        rank8,
        n_strings,
        path.to_string(),
    )
    .map_err(|e| BuildWriteError::Build(format!("Error: {}", e)))?;
    let mut store = sa_is_large::<I, _>(&mut seq, n, upper, &temp)
        .map_err(|e| BuildWriteError::Build(format!("Error: {}", e)))?;
    let summary = write_bwt_from_store::<I>(
        &mut store,
        &seq.data,
        seq.marker,
        sep,
        rev,
        sb,
        fb,
        out_path,
    )?;
    Ok(summary)
}


/// True when this input should use the external-memory byte collection path.
/// The in-memory/disk-backed full-text SA-IS path remains the default for
/// small and medium collections, preserving its speed and regression output.
fn use_external_byte_path(len: u64, width: CellWidth, regular: bool) -> bool {
    if width != CellWidth::One || !regular {
        return false;
    }
    std::env::var_os("GRLBWT_FORCE_EXTERNAL").is_some() || len > MAX_U32_SA_INPUT as u64
}

fn preflight_external_input(path: &str) -> Result<(), String> {
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("Error: cannot open input file {}: {}", path, e))?;
    let len = meta.len();
    if len == 0 {
        return Err("Error: the file is ill formed".to_string());
    }
    if len > usize::MAX as u64 {
        return Err(format!(
            "Error: input file is too large for this platform: {} bytes",
            len
        ));
    }
    Ok(())
}

fn choose_external_chunk_target() -> usize {
    let cli_mb = EXTERNAL_CHUNK_MB.load(Ordering::Relaxed);
    let override_bytes = if cli_mb > 0 {
        Some(cli_mb.saturating_mul(1 << 20))
    } else {
        std::env::var("GRLBWT_EXTERNAL_CHUNK_MB")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|&v| v > 0)
            .map(|mb| mb.saturating_mul(1 << 20))
    };
    let target = if let Some(v) = override_bytes {
        v
    } else {
        let avail = mem_available_bytes().unwrap_or(8u64 << 30);
        // A 32-bit SA-IS chunk peaks at roughly 7-9 bytes per input byte.
        // Dividing available memory by 24 leaves a generous safety margin
        // for allocator/page-cache fluctuations and for the recursive call.
        (avail / 24).max(1 << 20)
    };
    let threads = worker_count().max(1);
    let mut id_bits = 0usize;
    let mut cap = 1usize;
    while cap < threads {
        cap <<= 1;
        id_bits += 1;
    }
    let max_local = if id_bits < 32 {
        (1u64 << (32 - id_bits)) - 1
    } else {
        0
    };
    let par_cap = (threads as u64)
        .saturating_mul(max_local)
        .min(usize::MAX as u64) as usize;
    // Keep chunks below 4 GiB so a local suffix position fits in 32 bits and
    // each run record costs only 4 bytes.  The remaining margin accommodates
    // a complete final line when splitting at a separator.
    const HARD_CAP: usize = 3_900_000_000;
    (target as usize)
        .min(HARD_CAP)
        .min(par_cap.max(1))
        .max(1)
}

fn choose_external_parallelism(target: usize, total_threads: usize) -> usize {
    let total_threads = total_threads.max(1);
    let cli = EXTERNAL_PARALLEL.load(Ordering::Relaxed);
    if cli > 0 {
        return cli.min(32);
    }
    if let Some(v) = std::env::var("GRLBWT_EXTERNAL_PARALLEL")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
    {
        return v.min(32);
    }
    let avail = match mem_available_bytes() {
        Some(a) if a > 0 => a,
        _ => return 1,
    };
    // Each chunk's SA-IS peak is roughly 7-10 bytes per input byte.  Budget
    // conservatively (12 bytes/byte) and use at most half of currently
    // available memory for overlapping chunk builds, leaving the rest for the
    // input batch and allocator/OS headroom.
    let per_chunk = (target as u64).saturating_mul(12).max(1);
    let by_mem = ((avail / 2) / per_chunk).max(1) as usize;
    by_mem.min(8).min(total_threads).max(1)
}

fn read_next_external_chunk(
    file: &mut File,
    sep: u8,
    target: usize,
    pending: &mut Vec<u8>,
    block: &mut [u8],
) -> io::Result<Option<Vec<u8>>> {
    let mut chunk = std::mem::take(pending);
    loop {
        if chunk.len() >= target {
            if let Some(pos) = chunk.iter().rposition(|&b| b == sep) {
                let tail = chunk.split_off(pos + 1);
                *pending = tail;
                return Ok(Some(chunk));
            }
        }
        let want = if chunk.len() < target {
            (target - chunk.len()).min(block.len()).max(1)
        } else {
            block.len()
        };
        let n = file.read(&mut block[..want])?;
        if n == 0 {
            if chunk.is_empty() {
                return Ok(None);
            }
            if chunk.last() != Some(&sep) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "input file is ill formed",
                ));
            }
            return Ok(Some(chunk));
        }
        chunk.extend_from_slice(&block[..n]);
    }
}

struct TempRunGuard {
    paths: Vec<PathBuf>,
}

impl Default for TempRunGuard {
    fn default() -> Self {
        Self { paths: Vec::new() }
    }
}

impl Drop for TempRunGuard {
    fn drop(&mut self) {
        for path in &self.paths {
            let _ = std::fs::remove_file(path);
        }
    }
}

struct ExternalRun {
    path: PathBuf,
    base: u64,
    count: u64,
    width: u8,
}

#[inline(always)]
fn append_external_record(
    p: u64,
    width: u8,
    out: &mut [u8],
    fill: &mut usize,
    file: &mut File,
) -> io::Result<()> {
    let w = width as usize;
    if *fill + w > out.len() {
        file.write_all(&out[..*fill])?;
        *fill = 0;
    }
    let bytes = p.to_le_bytes();
    out[*fill..*fill + w].copy_from_slice(&bytes[..w]);
    *fill += w;
    Ok(())
}

fn write_external_run_file<I: Idx>(
    sa: &mut SaStore<I>,
    file: &mut File,
    width: u8,
    expected: usize,
) -> io::Result<()> {
    let mut out = try_alloc_vec::<u8>(1 << 20, "external run writer buffer")?;
    let mut fill = 0usize;
    let mut count = 0usize;
    match sa {
        SaStore::Mem(v) => {
            if v.len() != expected {
                return Err(io::Error::other("internal suffix-array length mismatch"));
            }
            for &val in v.iter() {
                let vu = val.to_u64();
                if vu == 0 || vu > expected as u64 {
                    return Err(io::Error::other("invalid suffix-array entry"));
                }
                append_external_record(vu - 1, width, &mut out, &mut fill, file)?;
                count += 1;
            }
        }
        SaStore::Disk(d) => {
            for i in 0..expected {
                let val = d.get(i)?;
                let vu = val.to_u64();
                if vu == 0 || vu > expected as u64 {
                    return Err(io::Error::other("invalid suffix-array entry"));
                }
                append_external_record(vu - 1, width, &mut out, &mut fill, file)?;
                count += 1;
            }
        }
    }
    if fill > 0 {
        file.write_all(&out[..fill])?;
    }
    if count != expected {
        return Err(io::Error::other("incomplete suffix array"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn process_external_chunk<I: Idx>(
    data: Vec<u8>,
    sep: u8,
    rank8: [u8; 256],
    n_strings: usize,
    file: &mut File,
    width: u8,
    temp: &TempCtx,
) -> io::Result<()> {
    let n = data.len();
    let upper = n_strings
        .checked_add(255)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "chunk alphabet too large"))?;
    let mut seq = ByteSeq::<I>::build_chunk(data, sep, 255, rank8, n_strings)?;
    let mut sa = sa_is_large::<I, _>(&mut seq, n, upper, temp)?;
    write_external_run_file(&mut sa, file, width, n)?;
    Ok(())
}

struct SuffixCtx<'a> {
    data: &'a [u8],
    sep: u8,
}

#[derive(Clone, Copy)]
struct ExternalHeapItem {
    pos: u64,
    key: u64,
    has_sep: bool,
    pred: u8,
    run: u32,
}

impl<'a> SuffixCtx<'a> {
    #[inline(always)]
    fn compare_from(&self, mut a: usize, mut b: usize) -> std::cmp::Ordering {
        let data = self.data;
        let sep = self.sep;
        loop {
            let ca = unsafe { *data.get_unchecked(a) };
            let cb = unsafe { *data.get_unchecked(b) };
            if ca != cb {
                return ca.cmp(&cb);
            }
            if ca == sep {
                return a.cmp(&b);
            }
            a += 1;
            b += 1;
        }
    }

    #[inline(always)]
    fn less(&self, a: &ExternalHeapItem, b: &ExternalHeapItem) -> bool {
        if a.key != b.key {
            return a.key < b.key;
        }
        if a.has_sep {
            if b.has_sep {
                return a.pos < b.pos;
            }
            return self.compare_from(a.pos as usize, b.pos as usize)
                == std::cmp::Ordering::Less;
        }
        if b.has_sep {
            return self.compare_from(a.pos as usize, b.pos as usize)
                == std::cmp::Ordering::Less;
        }
        // Equal first eight bytes, neither suffix ended yet.
        self.compare_from(a.pos as usize + 8, b.pos as usize + 8)
            == std::cmp::Ordering::Less
    }

    #[inline(always)]
    fn prefetch_pos(&self, pos: u64) {
        let p = pos as usize;
        let n = self.data.len();
        if p < n {
            let ptr = self.data.as_ptr();
            unsafe { prefetch_read(ptr.add(p)) };
            // The key load starts at p (8 bytes) and the predecessor byte is
            // at p-1.  Only prefetch an adjacent cache line when either side
            // actually crosses a 64-byte boundary; most suffixes need one line.
            let off = p & 63;
            if p > 0 && off == 0 {
                unsafe { prefetch_read(ptr.add(p - 1)) };
            }
            let q = p + 7;
            if off > 56 && q < n {
                unsafe { prefetch_read(ptr.add(q)) };
            }
        }
    }

    #[inline(always)]
    fn make_item(&self, pos: u64, run: u32) -> ExternalHeapItem {
        let p = pos as usize;
        let n = self.data.len();
        let sep = self.sep;
        let pred = if p == 0 {
            sep
        } else {
            unsafe { *self.data.get_unchecked(p - 1) }
        };
        let (key, has_sep) = if p + 8 <= n {
            let raw = unsafe { std::ptr::read_unaligned(self.data.as_ptr().add(p) as *const u64) };
            let sepw = (sep as u64).wrapping_mul(0x0101_0101_0101_0101);
            let y = raw ^ sepw;
            let eq = y.wrapping_sub(0x0101_0101_0101_0101)
                & !y
                & 0x8080_8080_8080_8080;
            if eq != 0 {
                let k = (eq.trailing_zeros() as usize) / 8;
                let shifted = raw.swap_bytes();
                let keep = !0u64 << (8 * (7 - k));
                (shifted & keep, true)
            } else {
                (raw.swap_bytes(), false)
            }
        } else {
            let mut key = 0u64;
            let mut found = false;
            for k in 0..8usize {
                let j = p + k;
                if j >= n {
                    key <<= 8 * (7 - k);
                    found = true;
                    break;
                }
                let b = unsafe { *self.data.get_unchecked(j) };
                key = (key << 8) | b as u64;
                if b == sep {
                    key <<= 8 * (7 - k);
                    found = true;
                    break;
                }
            }
            (key, found)
        };
        ExternalHeapItem {
            pos,
            key,
            has_sep,
            pred,
            run,
        }
    }
}

struct MergeHeap {
    items: Vec<ExternalHeapItem>,
}

impl MergeHeap {
    fn new() -> Self {
        Self { items: Vec::new() }
    }

    fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    #[inline(always)]
    fn min(&self) -> ExternalHeapItem {
        self.items[0]
    }

    fn push(&mut self, item: ExternalHeapItem, ctx: &SuffixCtx<'_>) {
        self.items.push(item);
        let mut i = self.items.len() - 1;
        while i > 0 {
            let parent = (i - 1) >> 1;
            if !ctx.less(&self.items[i], &self.items[parent]) {
                break;
            }
            self.items.swap(i, parent);
            i = parent;
        }
    }

    /// Replace the minimum element with `item`, which is the next suffix from
    /// the same already-sorted run and is therefore no smaller than the old
    /// minimum.  Sifting down once is equivalent to pop-then-push but halves
    /// the heap work for the millions-to-billions of merge steps.
    #[inline(always)]
    fn replace_min(&mut self, item: ExternalHeapItem, ctx: &SuffixCtx<'_>) {
        self.items[0] = item;
        let len = self.items.len();
        let mut i = 0usize;
        loop {
            let l = (i << 1) + 1;
            if l >= len {
                break;
            }
            let r = l + 1;
            let mut m = l;
            if r < len && ctx.less(&self.items[r], &self.items[l]) {
                m = r;
            }
            if !ctx.less(&self.items[m], &self.items[i]) {
                break;
            }
            self.items.swap(i, m);
            i = m;
        }
    }

    fn pop_min(&mut self, ctx: &SuffixCtx<'_>) -> Option<ExternalHeapItem> {
        if self.items.is_empty() {
            return None;
        }
        let min = self.items.swap_remove(0);
        let len = self.items.len();
        if len == 0 {
            return Some(min);
        }
        let mut i = 0usize;
        loop {
            let l = (i << 1) + 1;
            if l >= len {
                break;
            }
            let r = l + 1;
            let mut m = l;
            if r < len && ctx.less(&self.items[r], &self.items[l]) {
                m = r;
            }
            if !ctx.less(&self.items[m], &self.items[i]) {
                break;
            }
            self.items.swap(i, m);
            i = m;
        }
        Some(min)
    }
}

struct ExternalRunReader {
    file: File,
    base: u64,
    remaining: u64,
    width: u8,
    buf: Vec<u8>,
    pos: usize,
    len: usize,
}

impl ExternalRunReader {
    fn new(file: File, run: &ExternalRun) -> io::Result<Self> {
        Ok(Self {
            file,
            base: run.base,
            remaining: run.count,
            width: run.width,
            buf: try_alloc_vec::<u8>(1 << 20, "external run reader buffer")?,
            pos: 0,
            len: 0,
        })
    }

    fn refill(&mut self) -> io::Result<()> {
        self.pos = 0;
        self.len = 0;
        if self.remaining == 0 {
            return Ok(());
        }
        let w = self.width as usize;
        let max_records = self.buf.len() / w;
        let cnt = (self.remaining as usize).min(max_records);
        let bytes = cnt * w;
        let mut got = 0usize;
        while got < bytes {
            let n = self.file.read(&mut self.buf[got..bytes])?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "temporary run file is truncated",
                ));
            }
            got += n;
        }
        self.len = bytes;
        Ok(())
    }

    fn next_local(&mut self) -> io::Result<Option<u64>> {
        if self.remaining == 0 {
            return Ok(None);
        }
        let w = self.width as usize;
        if self.pos + w > self.len {
            self.refill()?;
        }
        let off = match self.width {
            4 => {
                let b = &self.buf[self.pos..self.pos + 4];
                u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u64
            }
            _ => {
                let b = &self.buf[self.pos..self.pos + 8];
                u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
            }
        };
        self.pos += w;
        self.remaining -= 1;
        Ok(Some(self.base + off))
    }
}

#[inline(always)]
fn append_external_bwt_run(buf: &mut Vec<u8>, sym: u8, len: u64, sb: usize, fb: usize) {
    if sb == 1 && fb == 4 {
        if buf.capacity() - buf.len() < 5 {
            buf.reserve(5);
        }
        append_run_1_4(buf, sym, len);
    } else if sb == 1 && fb == 5 {
        if buf.capacity() - buf.len() < 6 {
            buf.reserve(6);
        }
        let n = buf.len();
        let b = len.to_le_bytes();
        unsafe {
            let p = buf.as_mut_ptr().add(n);
            *p = sym;
            std::ptr::copy_nonoverlapping(b.as_ptr(), p.add(1), 5);
            buf.set_len(n + 6);
        }
    } else {
        append_run(buf, sym, len, sb, fb);
    }
}

struct ExternalLookahead {
    reader: ExternalRunReader,
    queue: VecDeque<ExternalHeapItem>,
}

const LOOKAHEAD: usize = 64;
const REFILL_LOW: usize = LOOKAHEAD / 2;

#[inline(never)]
fn refill_lookahead(
    ctx: &SuffixCtx<'_>,
    state: &mut ExternalLookahead,
    scratch: &mut Vec<u64>,
) -> io::Result<()> {
    scratch.clear();
    let want = LOOKAHEAD - state.queue.len();
    for _ in 0..want {
        match state.reader.next_local()? {
            Some(p) => scratch.push(p),
            None => break,
        }
    }
    // Issue all random text-line reads before consuming any of them so the
    // memory subsystem can overlap their latencies (MLP).  The merge then uses
    // precomputed 8-byte prefixes and predecessor bytes without touching the
    // large input buffer on the critical path.
    for &p in scratch.iter() {
        ctx.prefetch_pos(p);
    }
    for &p in scratch.iter() {
        state.queue.push_back(ctx.make_item(p, 0));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn merge_external_runs(
    runs: &[ExternalRun],
    input: &[u8],
    sep: u8,
    sb: usize,
    fb: usize,
    out_path: &str,
) -> Result<BwtSummary, BuildWriteError> {
    let ctx = SuffixCtx { data: input, sep };
    let mut states = Vec::with_capacity(runs.len());
    let mut scratch: Vec<u64> = Vec::with_capacity(LOOKAHEAD);
    for run in runs {
        let f = File::open(&run.path)
            .map_err(|e| BuildWriteError::Build(format!("Error: {}", e)))?;
        let reader = ExternalRunReader::new(f, run)
            .map_err(|e| BuildWriteError::Build(format!("Error: {}", e)))?;
        let mut state = ExternalLookahead {
            reader,
            queue: VecDeque::with_capacity(LOOKAHEAD),
        };
        refill_lookahead(&ctx, &mut state, &mut scratch)
            .map_err(|e| BuildWriteError::Build(format!("Error: {}", e)))?;
        states.push(state);
    }
    let mut heap = MergeHeap::new();
    for (i, state) in states.iter().enumerate() {
        if let Some(&item) = state.queue.front() {
            let mut item = item;
            item.run = i as u32;
            heap.push(item, &ctx);
        }
    }

    let mut file = File::create(out_path).map_err(BuildWriteError::Write)?;
    file.write_all(&(sb as u64).to_le_bytes())
        .map_err(BuildWriteError::Write)?;
    file.write_all(&(fb as u64).to_le_bytes())
        .map_err(BuildWriteError::Write)?;

    const FLUSH_LIMIT: usize = 16 << 20;
    let mut buf: Vec<u8> = Vec::with_capacity(FLUSH_LIMIT + 16);
    let mut last_sym: Option<u8> = None;
    let mut run_len: u64 = 0;
    let mut n_runs: usize = 0;
    let mut total: u64 = 0;

    while !heap.is_empty() {
        let item = heap.min();
        let sym = item.pred;
        if last_sym == Some(sym) {
            run_len += 1;
        } else {
            if let Some(ls) = last_sym {
                append_external_bwt_run(&mut buf, ls, run_len, sb, fb);
                if buf.len() >= FLUSH_LIMIT {
                    file.write_all(&buf).map_err(BuildWriteError::Write)?;
                    buf.clear();
                }
            }
            last_sym = Some(sym);
            run_len = 1;
            n_runs += 1;
        }
        total += 1;

        let ri = item.run as usize;
        let state = &mut states[ri];
        state.queue.pop_front();
        if state.queue.len() <= REFILL_LOW {
            refill_lookahead(&ctx, state, &mut scratch)
                .map_err(|e| BuildWriteError::Build(format!("Error: {}", e)))?;
        }
        if let Some(&next_item) = state.queue.front() {
            let mut next_item = next_item;
            next_item.run = item.run;
            heap.replace_min(next_item, &ctx);
        } else {
            heap.pop_min(&ctx);
        }
    }
    if let Some(ls) = last_sym {
        append_external_bwt_run(&mut buf, ls, run_len, sb, fb);
    }
    if !buf.is_empty() {
        file.write_all(&buf).map_err(BuildWriteError::Write)?;
    }
    if total != input.len() as u64 {
        return Err(BuildWriteError::Build(
            "Error: internal external-BWT merge count mismatch".to_string(),
        ));
    }
    Ok(BwtSummary {
        sb,
        fb,
        n_runs,
        n_total: total,
    })
}

fn build_external_byte_rl_bwt(
    path: &str,
    out_path: &str,
) -> Result<(CollectionStats, BwtSummary), BuildWriteError> {
    let map_build = |e: io::Error| BuildWriteError::Build(format!("Error: {}", e));
    let meta = std::fs::metadata(path).map_err(|e| map_build(e))?;
    let len_u64 = meta.len();
    let n = usize::try_from(len_u64)
        .map_err(|_| BuildWriteError::Build("Error: input file is too large for this platform".to_string()))?;
    if n == 0 {
        return Err(BuildWriteError::Build(
            "Error: the file is ill formed".to_string(),
        ));
    }
    let file = File::open(path).map_err(|e| map_build(e))?;
    let mut last = [0u8; 1];
    file.read_exact_at(&mut last, len_u64 - 1)
        .map_err(|e| map_build(e))?;
    let sep = last[0];

    // A run stores one local offset per suffix: four bytes while chunks are
    // kept below 4 GiB.  The temporary directory must hold all run files.
    let min_temp = len_u64.saturating_mul(4);
    let mut temp = TempCtx::new(min_temp).map_err(|e| map_build(e))?;
    temp.force_mem_sa = true;
    let mut guard = TempRunGuard::default();
    let mut runs: Vec<ExternalRun> = Vec::new();

    let profile = std::env::var_os("GRLBWT_PROFILE").is_some();
    let t_start = std::time::Instant::now();
    let target = choose_external_chunk_target();
    if profile {
        eprintln!(
            "external: input={} bytes chunk_target={} bytes",
            len_u64, target
        );
    }
    let mut reader_file = file;
    let mut pending: Vec<u8> = Vec::new();
    let mut block = try_alloc_vec::<u8>(8 << 20, "external input buffer").map_err(|e| map_build(e))?;
    let mut rank8 = [0u8; 256];
    let mut rr = 0usize;
    for b in 0..256usize {
        if b as u8 != sep {
            rank8[b] = rr as u8;
            rr += 1;
        }
    }

    let total_threads = worker_count().max(1);
    let parallel = choose_external_parallelism(target, total_threads);
    let per_chunk_threads = (total_threads / parallel).max(1);
    if profile {
        eprintln!(
            "external: parallel_chunks={} per_chunk_threads={}",
            parallel, per_chunk_threads
        );
    }

    let mut min_sym = 255u8;
    let mut max_sym = 0u8;
    let mut total_freq = [0usize; 256];
    let mut total_strings = 0usize;
    let mut base = 0u64;
    loop {
        let mut metas: Vec<(PathBuf, u64, usize, u8)> = Vec::new();
        let mut chunks: Vec<Vec<u8>> = Vec::new();
        let mut files: Vec<File> = Vec::new();
        for _ in 0..parallel {
            let chunk = match read_next_external_chunk(
                &mut reader_file,
                sep,
                target,
                &mut pending,
                &mut block,
            )
            .map_err(|e| map_build(e))?
            {
                Some(c) => c,
                None => break,
            };
            let chunk_len = chunk.len();
            if chunk_len == 0 {
                continue;
            }
            let (run_file, run_path) = temp.create_file().map_err(|e| map_build(e))?;
            guard.paths.push(run_path.clone());
            let width = if chunk_len <= u32::MAX as usize {
                4u8
            } else {
                8u8
            };
            metas.push((run_path, base, chunk_len, width));
            base = base.saturating_add(chunk_len as u64);
            chunks.push(chunk);
            files.push(run_file);
        }
        if chunks.is_empty() {
            break;
        }
        let prev_threads = WORKER_THREADS.load(Ordering::Relaxed);
        WORKER_THREADS.store(per_chunk_threads, Ordering::Relaxed);
        let results: Vec<io::Result<(u8, u8, [usize; 256], usize)>> =
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(chunks.len());
                for ((data, mut run_file), width) in chunks
                    .into_iter()
                    .zip(files.into_iter())
                    .zip(metas.iter().map(|m| m.3))
                {
                    let temp_ref = &temp;
                    handles.push(scope.spawn(move || -> io::Result<(u8, u8, [usize; 256], usize)> {
                        let (mn, mx, fr, ns) = scan_stats(&data, sep);
                        if mn < sep {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "the file is ill formed",
                            ));
                        }
                        let chunk_len = data.len();
                        let use_u32 = chunk_len <= u32::MAX as usize
                            && ns <= (u32::MAX as usize).saturating_sub(256);
                        if use_u32 {
                            process_external_chunk::<u32>(
                                data,
                                sep,
                                rank8,
                                ns,
                                &mut run_file,
                                width,
                                temp_ref,
                            )?;
                        } else {
                            process_external_chunk::<u64>(
                                data,
                                sep,
                                rank8,
                                ns,
                                &mut run_file,
                                width,
                                temp_ref,
                            )?;
                        }
                        drop(run_file);
                        Ok((mn, mx, fr, ns))
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("external chunk worker panicked"))
                    .collect()
            });
        WORKER_THREADS.store(prev_threads, Ordering::Relaxed);
        for ((run_path, chunk_base, chunk_len, width), res) in
            metas.into_iter().zip(results.into_iter())
        {
            let (mn, mx, fr, ns) = res.map_err(|e| map_build(e))?;
            if mn < min_sym {
                min_sym = mn;
            }
            if mx > max_sym {
                max_sym = mx;
            }
            for i in 0..256 {
                total_freq[i] += fr[i];
            }
            total_strings = total_strings.saturating_add(ns);
            runs.push(ExternalRun {
                path: run_path,
                base: chunk_base,
                count: chunk_len as u64,
                width,
            });
        }
    }
    if base != len_u64 || min_sym != sep || !pending.is_empty() {
        return Err(BuildWriteError::Build(
            "Error: the file is ill formed".to_string(),
        ));
    }
    drop(block);
    drop(pending);
    let t_chunks = std::time::Instant::now();
    if profile {
        eprintln!(
            "external chunks: runs={} elapsed={:.3}s rss={:.1}MiB hwm={:.1}MiB",
            runs.len(),
            (t_chunks - t_start).as_secs_f64(),
            vm_rss_mib().unwrap_or(-1.0),
            vm_hwm_mib().unwrap_or(-1.0)
        );
    }

    let max_sym_freq = total_freq.iter().copied().max().unwrap_or(0);
    let stats = CollectionStats {
        values: Vec::new(),
        sep: sep as u64,
        min_sym: min_sym as u64,
        max_sym: max_sym as u64,
        n_syms: n,
        n_strings: total_strings,
        max_sym_freq,
        sep_positions: Vec::new(),
    };
    let alphabet_after_grammar = stats.max_sym as usize + 4;
    let sb = bytes_for_bits(sym_width(alphabet_after_grammar as u64));
    let fb = bytes_for_bits(sym_width(stats.max_sym_freq as u64)).max(1);

    let input_file = File::open(path).map_err(|e| map_build(e))?;
    let input = read_file_bytes_parallel(&input_file, None).map_err(|e| map_build(e))?;
    if input.len() != n || input.last().copied() != Some(sep) {
        return Err(BuildWriteError::Build(
            "Error: input file changed while building BWT".to_string(),
        ));
    }
    let t_loaded = std::time::Instant::now();
    if profile {
        eprintln!(
            "external input loaded: elapsed={:.3}s rss={:.1}MiB hwm={:.1}MiB",
            (t_loaded - t_chunks).as_secs_f64(),
            vm_rss_mib().unwrap_or(-1.0),
            vm_hwm_mib().unwrap_or(-1.0)
        );
    }
    let summary = merge_external_runs(&runs, &input, sep, sb, fb, out_path)?;
    if profile {
        let t_end = std::time::Instant::now();
        eprintln!(
            "external merge: elapsed={:.3}s total={:.3}s rss={:.1}MiB hwm={:.1}MiB",
            (t_end - t_loaded).as_secs_f64(),
            (t_end - t_start).as_secs_f64(),
            vm_rss_mib().unwrap_or(-1.0),
            vm_hwm_mib().unwrap_or(-1.0)
        );
    }
    drop(input);
    drop(guard);
    Ok((stats, summary))
}

fn try_build_compact_write(
    path: &str,
    out_path: &str,
) -> Result<Option<(CollectionStats, BwtSummary)>, BuildWriteError> {
    let file = File::open(path).map_err(|e| BuildWriteError::Build(e.to_string()))?;
    let meta = file.metadata().ok();
    let regular = meta.as_ref().map(|m| m.is_file()).unwrap_or(false);
    let limit = if regular {
        None
    } else {
        mem_available_bytes().map(|a| (a / 8).max(1))
    };
    let mut data = read_file_bytes_parallel(&file, limit)
        .map_err(|e| BuildWriteError::Build(format!("Error: {}", e)))?;
    if data.is_empty() {
        return Err(BuildWriteError::Build(
            "Error: the file is ill formed".to_string(),
        ));
    }
    let last = *data.last().unwrap();
    let sep = last;
    let (min_sym, max_sym, freq, n_strings) = scan_stats(&data, sep);
    let mut present = [false; 256];
    for (i, &f) in freq.iter().enumerate() {
        present[i] = f != 0;
    }
    if sep != min_sym || last != sep {
        return Err(BuildWriteError::Build(
            "Error: the file is ill formed".to_string(),
        ));
    }
    let distinct_real: usize = present.iter().filter(|&&p| p).count() - 1;
    let n = data.len();
    let upper = n_strings.checked_add(distinct_real).ok_or_else(|| {
        BuildWriteError::Build("Error: input has too many strings for this platform".to_string())
    })?;
    let mut max_sym_freq = 0usize;
    for &f in &freq {
        if f > max_sym_freq {
            max_sym_freq = f;
        }
    }
    let mut rank = [0usize; 256];
    let mut rev: Vec<u8> = Vec::with_capacity(distinct_real);
    let mut r = 0usize;
    for b in 0..256usize {
        if b as u8 != sep && present[b] {
            rank[b] = r;
            rev.push(b as u8);
            r += 1;
        }
    }
    let stats = CollectionStats {
        values: Vec::new(),
        sep: sep as u64,
        min_sym: min_sym as u64,
        max_sym: max_sym as u64,
        n_syms: n,
        n_strings,
        max_sym_freq,
        sep_positions: Vec::new(),
    };
    let alphabet_after_grammar = stats.max_sym as usize + 4;
    let sb = bytes_for_bits(sym_width(alphabet_after_grammar as u64));
    let fb = bytes_for_bits(sym_width(stats.max_sym_freq as u64)).max(1);

    let force_disk = std::env::var_os("GRLBWT_FORCE_DISK_SA").is_some();
    let force_u64 = std::env::var_os("GRLBWT_FORCE_U64_SA").is_some();
    if force_disk || force_u64 || n >= DISK_SA_THRESHOLD || n > MAX_U32_SA_INPUT {
        let mut rank8 = [0u8; 256];
        for b in 0..256usize {
            if present[b] && b as u8 != sep {
                rank8[b] = rank[b] as u8;
            }
        }
        let summary = if !force_u64 && n <= MAX_U32_SA_INPUT {
            build_byte_seq_large::<u32>(
                data,
                sep,
                distinct_real,
                rank8,
                n_strings,
                path,
                n,
                upper,
                &rev,
                sb,
                fb,
                out_path,
            )?
        } else {
            build_byte_seq_large::<u64>(
                data,
                sep,
                distinct_real,
                rank8,
                n_strings,
                path,
                n,
                upper,
                &rev,
                sb,
                fb,
                out_path,
            )?
        };
        return Ok(Some((stats, summary)));
    }

    if upper <= 256 {
        let mut sid = 0usize;
        for v in data.iter_mut() {
            let orig = *v;
            if orig == sep {
                *v = sid as u8;
                sid += 1;
            } else {
                *v = (n_strings + rank[orig as usize]) as u8;
            }
        }
        let sa = sa_is_compact(&data, upper);
        let out_syms = map_seq_u8(&data, sep, n_strings, &rev);
        drop(data);
        let summary = write_compact_bwt(&out_syms, &sa, sep, sb, fb, out_path)?;
        Ok(Some((stats, summary)))
    } else {
        let mut seq = Vec::with_capacity(n);
        let mut sid = 0u32;
        for &orig in &data {
            if orig == sep {
                seq.push(sid);
                sid += 1;
            } else {
                seq.push((n_strings + rank[orig as usize]) as u32);
            }
        }
        drop(data);
        let sa = sa_is_compact(&seq, upper);
        let out_syms = if upper <= i32::MAX as usize {
            map_seq_u32(&seq, sep, n_strings, &rev)
        } else {
            map_seq_u32_scalar(&seq, sep, n_strings, &rev)
        };
        drop(seq);
        let summary = write_compact_bwt(&out_syms, &sa, sep, sb, fb, out_path)?;
        Ok(Some((stats, summary)))
    }
}

/// Convert the transformed alphabet ranks back to the original text bytes
/// that precede each suffix.  Separator ranks all map to `sep`.
fn map_seq_u8(seq: &[u8], sep: u8, n_strings: usize, rev: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(seq.len());
    for &v in seq {
        let sv = v as usize;
        out.push(if sv < n_strings { sep } else { rev[sv - n_strings] });
    }
    out
}

fn map_seq_u32_scalar(seq: &[u32], sep: u8, n_strings: usize, rev: &[u8]) -> Vec<u8> {
    let n = seq.len();
    let mut out = Vec::with_capacity(n);
    for &v in seq {
        let sv = v as usize;
        out.push(if sv < n_strings { sep } else { rev[sv - n_strings] });
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn map_seq_u32_avx2(seq: &[u32], sep: u8, n_strings: usize, rev: &[u8]) -> Vec<u8> {
    use std::arch::x86_64::*;
    let n = seq.len();
    let mut out: Vec<u8> = Vec::with_capacity(n);
    let out_ptr = out.as_mut_ptr();
    let seq_ptr = seq.as_ptr();
    let mut rev32 = [0i32; 256];
    for (i, &b) in rev.iter().enumerate() {
        rev32[i] = b as i32;
    }
    let nstr = _mm256_set1_epi32(n_strings as i32);
    let nstr_m1 = _mm256_set1_epi32(n_strings as i32 - 1);
    let sepv = _mm256_set1_epi32(sep as i32);
    let zero128 = _mm_setzero_si128();
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_loadu_si256(seq_ptr.add(i) as *const __m256i);
        let real = _mm256_cmpgt_epi32(v, nstr_m1);
        let idx = _mm256_and_si256(_mm256_sub_epi32(v, nstr), real);
        let gathered = _mm256_i32gather_epi32(rev32.as_ptr() as *const i32, idx, 4);
        let mapped = _mm256_blendv_epi8(sepv, gathered, real);
        let lo = _mm256_castsi256_si128(mapped);
        let hi = _mm256_extracti128_si256(mapped, 1);
        let p16 = _mm_packs_epi32(lo, hi);
        let p8 = _mm_packus_epi16(p16, zero128);
        let packed = _mm_cvtsi128_si64(p8) as u64;
        std::ptr::write_unaligned(out_ptr.add(i) as *mut u64, packed);
        i += 8;
    }
    while i < n {
        let v = *seq_ptr.add(i) as usize;
        *out_ptr.add(i) = if v < n_strings { sep } else { rev[v - n_strings] };
        i += 1;
    }
    out.set_len(n);
    out
}

fn map_seq_u32(seq: &[u32], sep: u8, n_strings: usize, rev: &[u8]) -> Vec<u8> {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { map_seq_u32_avx2(seq, sep, n_strings, rev) };
        }
    }
    map_seq_u32_scalar(seq, sep, n_strings, rev)
}

#[inline(always)]
fn append_run(buf: &mut Vec<u8>, sym: u8, len: u64, sb: usize, fb: usize) {
    if sb == 1 {
        buf.push(sym);
    } else {
        let b = (sym as u64).to_le_bytes();
        buf.extend_from_slice(&b[..sb]);
    }
    match fb {
        1 => buf.push(len as u8),
        2 => buf.extend_from_slice(&(len as u16).to_le_bytes()),
        3 => {
            let b = (len as u32).to_le_bytes();
            buf.extend_from_slice(&b[..3]);
        }
        4 => buf.extend_from_slice(&(len as u32).to_le_bytes()),
        8 => buf.extend_from_slice(&len.to_le_bytes()),
        _ => {
            let b = len.to_le_bytes();
            buf.extend_from_slice(&b[..fb]);
        }
    }
}

#[inline(always)]
fn append_run_1_4(buf: &mut Vec<u8>, sym: u8, len: u64) {
    let n = buf.len();
    debug_assert!(n + 5 <= buf.capacity());
    unsafe {
        let p = buf.as_mut_ptr().add(n);
        *p = sym;
        std::ptr::copy_nonoverlapping((len as u32).to_le_bytes().as_ptr(), p.add(1), 4);
        buf.set_len(n + 5);
    }
}

#[inline]
fn push_bwt_run(buf: &mut Vec<u8>, sym: u8, len: u64, sb: usize, fb: usize) {
    if sb == 1 && fb == 4 {
        if buf.capacity() - buf.len() < 5 {
            buf.reserve(5);
        }
        append_run_1_4(buf, sym, len);
    } else {
        append_run(buf, sym, len, sb, fb);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_bwt_run(
    buf: &mut Vec<u8>,
    file: &mut File,
    sym: u8,
    len: u64,
    sb: usize,
    fb: usize,
    flush_limit: usize,
    n_runs: &mut usize,
) -> io::Result<()> {
    if buf.len() >= flush_limit {
        file.write_all(buf)?;
        buf.clear();
    }
    push_bwt_run(buf, sym, len, sb, fb);
    *n_runs += 1;
    Ok(())
}

struct BwtChunk {
    first_sym: u8,
    first_len: u64,
    last_sym: u8,
    last_len: u64,
    single: bool,
    body: Vec<u8>,
    body_runs: usize,
}

struct BwtChunkBuilder {
    sb: usize,
    fb: usize,
    have: bool,
    first_done: bool,
    first_sym: u8,
    first_len: u64,
    pending_sym: u8,
    pending_len: u64,
    body: Vec<u8>,
    body_runs: usize,
}

impl BwtChunkBuilder {
    fn new(cap: usize, sb: usize, fb: usize) -> Self {
        Self {
            sb,
            fb,
            have: false,
            first_done: false,
            first_sym: 0,
            first_len: 0,
            pending_sym: 0,
            pending_len: 0,
            body: Vec::with_capacity(cap),
            body_runs: 0,
        }
    }

    #[inline]
    fn push(&mut self, sym: u8) {
        if !self.have {
            self.have = true;
            self.pending_sym = sym;
            self.pending_len = 1;
        } else if sym == self.pending_sym {
            self.pending_len += 1;
        } else {
            if !self.first_done {
                self.first_sym = self.pending_sym;
                self.first_len = self.pending_len;
                self.first_done = true;
            } else {
                push_bwt_run(
                    &mut self.body,
                    self.pending_sym,
                    self.pending_len,
                    self.sb,
                    self.fb,
                );
                self.body_runs += 1;
            }
            self.pending_sym = sym;
            self.pending_len = 1;
        }
    }

    fn finish(self) -> BwtChunk {
        if self.first_done {
            BwtChunk {
                first_sym: self.first_sym,
                first_len: self.first_len,
                last_sym: self.pending_sym,
                last_len: self.pending_len,
                single: false,
                body: self.body,
                body_runs: self.body_runs,
            }
        } else {
            BwtChunk {
                first_sym: self.pending_sym,
                first_len: self.pending_len,
                last_sym: self.pending_sym,
                last_len: self.pending_len,
                single: true,
                body: self.body,
                body_runs: 0,
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_bwt_chunk<I: Idx>(
    source: SaSource<'_, I>,
    start: usize,
    end: usize,
    data: &[u8],
    marker: u8,
    sep: u8,
    rev: &[u8],
    sb: usize,
    fb: usize,
) -> io::Result<BwtChunk> {
    const PF: usize = 16;
    let rec_width = sb + fb;
    let mut b = BwtChunkBuilder::new((end - start).saturating_mul(rec_width), sb, fb);
    let data_ptr = data.as_ptr();
    let rev_ptr = rev.as_ptr();
    match source {
        SaSource::Mem(m) => {
            let sa = &m[start..end];
            for (j, &v) in sa.iter().enumerate() {
                if j + PF < sa.len() {
                    let vf = sa[j + PF];
                    if vf > I::one() {
                        let pf = (vf.to_u64() - 2) as usize;
                        unsafe { prefetch_read(data_ptr.add(pf)) };
                    }
                }
                let p = (v.to_u64() - 1) as usize;
                let mapped = if p == 0 {
                    marker
                } else {
                    unsafe { *data_ptr.add(p - 1) }
                };
                let sym = if mapped == marker {
                    sep
                } else {
                    unsafe { *rev_ptr.add(mapped as usize) }
                };
                b.push(sym);
            }
        }
        SaSource::Disk { .. } => {
            const BLK: usize = 32768;
            let mut buf = try_zeroed_idx::<I>(BLK.min(end - start), "BWT SA chunk buffer")?;
            let mut pos = start;
            while pos < end {
                let cnt = (end - pos).min(BLK);
                read_sa_range(source, pos, &mut buf[..cnt])?;
                for j in 0..cnt {
                    if j + PF < cnt {
                        let vf = buf[j + PF];
                        if vf > I::one() {
                            let pf = (vf.to_u64() - 2) as usize;
                            unsafe { prefetch_read(data_ptr.add(pf)) };
                        }
                    }
                    let v = buf[j];
                    let p = (v.to_u64() - 1) as usize;
                    let mapped = if p == 0 {
                        marker
                    } else {
                        unsafe { *data_ptr.add(p - 1) }
                    };
                    let sym = if mapped == marker {
                        sep
                    } else {
                        unsafe { *rev_ptr.add(mapped as usize) }
                    };
                    b.push(sym);
                }
                pos += cnt;
            }
        }
    }
    Ok(b.finish())
}

#[allow(clippy::too_many_arguments)]
fn write_bwt_parallel<I: Idx>(
    source: SaSource<'_, I>,
    n: usize,
    data: &[u8],
    marker: u8,
    sep: u8,
    rev: &[u8],
    sb: usize,
    fb: usize,
    file: &mut File,
) -> Result<BwtSummary, BuildWriteError> {
    let threads = worker_count();
    let rec_width = sb + fb;
    let chunk_entries = (2_000_000 / rec_width.max(1)).clamp(4096, 1 << 20);
    let nchunks = n.div_ceil(chunk_entries);
    const FLUSH_LIMIT: usize = 1 << 20;
    let mut buf: Vec<u8> = Vec::with_capacity(FLUSH_LIMIT + rec_width * 4 + 64);
    let mut pending: Option<(u8, u64)> = None;
    let mut n_runs = 0usize;
    let mut chunk0 = 0usize;
    while chunk0 < nchunks {
        let k = (nchunks - chunk0).min(threads);
        let encs: Vec<BwtChunk> = std::thread::scope(|scope| -> Result<Vec<BwtChunk>, BuildWriteError> {
            let mut handles = Vec::with_capacity(k);
            for ci in 0..k {
                let c = chunk0 + ci;
                let start = c * chunk_entries;
                let end = (start + chunk_entries).min(n);
                handles.push(scope.spawn(move || {
                    encode_bwt_chunk(source, start, end, data, marker, sep, rev, sb, fb)
                }));
            }
            let mut encs = Vec::with_capacity(k);
            for h in handles {
                let r = h
                    .join()
                    .map_err(|_| BuildWriteError::Build("Error: BWT worker panicked".to_string()))?;
                encs.push(r.map_err(|e| BuildWriteError::Build(e.to_string()))?);
            }
            Ok(encs)
        })?;
        for enc in encs {
            if enc.single {
                if let Some((ps, pl)) = pending {
                    if ps == enc.first_sym {
                        pending = Some((ps, pl + enc.first_len));
                    } else {
                        emit_bwt_run(
                            &mut buf,
                            file,
                            ps,
                            pl,
                            sb,
                            fb,
                            FLUSH_LIMIT,
                            &mut n_runs,
                        )
                        .map_err(BuildWriteError::Write)?;
                        pending = Some((enc.first_sym, enc.first_len));
                    }
                } else {
                    pending = Some((enc.first_sym, enc.first_len));
                }
            } else {
                if let Some((ps, pl)) = pending.take() {
                    if ps == enc.first_sym {
                        emit_bwt_run(
                            &mut buf,
                            file,
                            ps,
                            pl + enc.first_len,
                            sb,
                            fb,
                            FLUSH_LIMIT,
                            &mut n_runs,
                        )
                        .map_err(BuildWriteError::Write)?;
                    } else {
                        emit_bwt_run(
                            &mut buf,
                            file,
                            ps,
                            pl,
                            sb,
                            fb,
                            FLUSH_LIMIT,
                            &mut n_runs,
                        )
                        .map_err(BuildWriteError::Write)?;
                        emit_bwt_run(
                            &mut buf,
                            file,
                            enc.first_sym,
                            enc.first_len,
                            sb,
                            fb,
                            FLUSH_LIMIT,
                            &mut n_runs,
                        )
                        .map_err(BuildWriteError::Write)?;
                    }
                } else {
                    emit_bwt_run(
                        &mut buf,
                        file,
                        enc.first_sym,
                        enc.first_len,
                        sb,
                        fb,
                        FLUSH_LIMIT,
                        &mut n_runs,
                    )
                    .map_err(BuildWriteError::Write)?;
                }
                if !enc.body.is_empty() {
                    if buf.len() + enc.body.len() >= FLUSH_LIMIT {
                        if !buf.is_empty() {
                            file.write_all(&buf).map_err(BuildWriteError::Write)?;
                            buf.clear();
                        }
                        if enc.body.len() >= FLUSH_LIMIT {
                            file.write_all(&enc.body).map_err(BuildWriteError::Write)?;
                        } else {
                            buf.extend_from_slice(&enc.body);
                        }
                    } else {
                        buf.extend_from_slice(&enc.body);
                    }
                    n_runs += enc.body_runs;
                }
                pending = Some((enc.last_sym, enc.last_len));
            }
        }
        chunk0 += k;
    }
    if let Some((ps, pl)) = pending {
        emit_bwt_run(
            &mut buf,
            file,
            ps,
            pl,
            sb,
            fb,
            FLUSH_LIMIT,
            &mut n_runs,
        )
        .map_err(BuildWriteError::Write)?;
    }
    if !buf.is_empty() {
        file.write_all(&buf).map_err(BuildWriteError::Write)?;
    }
    Ok(BwtSummary {
        sb,
        fb,
        n_runs,
        n_total: n as u64,
    })
}

fn write_bwt_from_store<I: Idx>(
    sa: &mut SaStore<I>,
    data: &[u8],
    marker: u8,
    sep: u8,
    rev: &[u8],
    sb: usize,
    fb: usize,
    out_path: &str,
) -> Result<BwtSummary, BuildWriteError> {
    let n = data.len();
    let mut file = File::create(out_path).map_err(BuildWriteError::Write)?;
    file.write_all(&(sb as u64).to_le_bytes())
        .map_err(BuildWriteError::Write)?;
    file.write_all(&(fb as u64).to_le_bytes())
        .map_err(BuildWriteError::Write)?;

    if n > 0 && n >= PAR_MIN_PAR && worker_count() > 1 {
        sa.flush_dirty()
            .map_err(|e| BuildWriteError::Build(e.to_string()))?;
        let source = sa.read_source();
        return write_bwt_parallel::<I>(source, n, data, marker, sep, rev, sb, fb, &mut file);
    }

    const FLUSH_LIMIT: usize = 1 << 20;
    let mut buf: Vec<u8> = Vec::with_capacity(FLUSH_LIMIT + 16);
    let mut last_sym: Option<u8> = None;
    let mut run_len: u64 = 0;
    let mut n_runs: usize = 0;
    let data_ptr = data.as_ptr();
    let rev_ptr = rev.as_ptr();
    const PF: usize = 16;

    if sb == 1 && fb == 4 {
        for i in 0..n {
            if i + PF < n {
                if let Some(vf) = sa.peek(i + PF) {
                    if vf > I::one() {
                        let pf = (vf.to_u64() - 2) as usize;
                        unsafe { prefetch_read(data_ptr.add(pf)) };
                    }
                }
            }
            let v = sa
                .get(i)
                .map_err(|e| BuildWriteError::Build(e.to_string()))?;
            debug_assert!(v >= I::one());
            let p = (v.to_u64() - 1) as usize;
            let mapped = if p == 0 {
                marker
            } else {
                unsafe { *data_ptr.add(p - 1) }
            };
            let sym = if mapped == marker {
                sep
            } else {
                unsafe { *rev_ptr.add(mapped as usize) }
            };
            if last_sym == Some(sym) {
                run_len += 1;
            } else {
                if last_sym.is_some() {
                    if buf.len() >= FLUSH_LIMIT {
                        file.write_all(&buf).map_err(BuildWriteError::Write)?;
                        buf.clear();
                    }
                    append_run_1_4(&mut buf, last_sym.unwrap(), run_len);
                }
                last_sym = Some(sym);
                run_len = 1;
                n_runs += 1;
            }
        }
        if let Some(ls) = last_sym {
            if buf.len() >= FLUSH_LIMIT {
                file.write_all(&buf).map_err(BuildWriteError::Write)?;
                buf.clear();
            }
            append_run_1_4(&mut buf, ls, run_len);
        }
    } else {
        for i in 0..n {
            if i + PF < n {
                if let Some(vf) = sa.peek(i + PF) {
                    if vf > I::one() {
                        let pf = (vf.to_u64() - 2) as usize;
                        unsafe { prefetch_read(data_ptr.add(pf)) };
                    }
                }
            }
            let v = sa
                .get(i)
                .map_err(|e| BuildWriteError::Build(e.to_string()))?;
            debug_assert!(v >= I::one());
            let p = (v.to_u64() - 1) as usize;
            let mapped = if p == 0 {
                marker
            } else {
                unsafe { *data_ptr.add(p - 1) }
            };
            let sym = if mapped == marker {
                sep
            } else {
                unsafe { *rev_ptr.add(mapped as usize) }
            };
            if last_sym == Some(sym) {
                run_len += 1;
            } else {
                if let Some(ls) = last_sym {
                    if buf.len() >= FLUSH_LIMIT {
                        file.write_all(&buf).map_err(BuildWriteError::Write)?;
                        buf.clear();
                    }
                    append_run(&mut buf, ls, run_len, sb, fb);
                }
                last_sym = Some(sym);
                run_len = 1;
                n_runs += 1;
            }
        }
        if let Some(ls) = last_sym {
            if buf.len() >= FLUSH_LIMIT {
                file.write_all(&buf).map_err(BuildWriteError::Write)?;
                buf.clear();
            }
            append_run(&mut buf, ls, run_len, sb, fb);
        }
    }
    if !buf.is_empty() {
        file.write_all(&buf).map_err(BuildWriteError::Write)?;
    }
    Ok(BwtSummary {
        sb,
        fb,
        n_runs,
        n_total: n as u64,
    })
}

fn write_compact_bwt(
    out_syms: &[u8],
    sa: &[u32],
    sep: u8,
    sb: usize,
    fb: usize,
    out_path: &str,
) -> Result<BwtSummary, BuildWriteError> {
    let n = out_syms.len();
    let mut file = File::create(out_path).map_err(BuildWriteError::Write)?;
    file.write_all(&(sb as u64).to_le_bytes())
        .map_err(BuildWriteError::Write)?;
    file.write_all(&(fb as u64).to_le_bytes())
        .map_err(BuildWriteError::Write)?;

    const FLUSH_LIMIT: usize = 1 << 20;
    let mut buf: Vec<u8> = Vec::with_capacity(FLUSH_LIMIT + 16);
    let mut last_sym: Option<u8> = None;
    let mut run_len: u64 = 0;
    let mut n_runs: usize = 0;
    let sa_len = sa.len();
    let sa_ptr = sa.as_ptr();
    let syms_ptr = out_syms.as_ptr();
    const PF: usize = 16;

    if sb == 1 && fb == 4 {
        // Hot path for nucleotide/FASTA-style collections: one byte per
        // symbol and a 32-bit run length.  Prefetch the randomly indexed
        // preceding-symbol byte for upcoming suffix-array entries and append
        // fixed 5-byte records with a single unaligned 4-byte copy.
        for i in 0..sa_len {
            if i + PF < sa_len {
                let pf = (unsafe { *sa_ptr.add(i + PF) } - 1) as usize;
                if pf != 0 {
                    unsafe { prefetch_read(syms_ptr.add(pf - 1)) };
                }
            }
            let p = (unsafe { *sa_ptr.add(i) } - 1) as usize;
            let sym = if p == 0 {
                sep
            } else {
                unsafe { *syms_ptr.add(p - 1) }
            };
            if last_sym == Some(sym) {
                run_len += 1;
            } else {
                if last_sym.is_some() {
                    if buf.len() >= FLUSH_LIMIT {
                        file.write_all(&buf).map_err(BuildWriteError::Write)?;
                        buf.clear();
                    }
                    append_run_1_4(&mut buf, last_sym.unwrap(), run_len);
                }
                last_sym = Some(sym);
                run_len = 1;
                n_runs += 1;
            }
        }
        if let Some(ls) = last_sym {
            if buf.len() >= FLUSH_LIMIT {
                file.write_all(&buf).map_err(BuildWriteError::Write)?;
                buf.clear();
            }
            append_run_1_4(&mut buf, ls, run_len);
        }
    } else {
        for i in 0..sa_len {
            if i + PF < sa_len {
                let pf = (unsafe { *sa_ptr.add(i + PF) } - 1) as usize;
                if pf != 0 {
                    unsafe { prefetch_read(syms_ptr.add(pf - 1)) };
                }
            }
            let p = (unsafe { *sa_ptr.add(i) } - 1) as usize;
            let sym = if p == 0 {
                sep
            } else {
                unsafe { *syms_ptr.add(p - 1) }
            };
            if last_sym == Some(sym) {
                run_len += 1;
            } else {
                if let Some(ls) = last_sym {
                    if buf.len() >= FLUSH_LIMIT {
                        file.write_all(&buf).map_err(BuildWriteError::Write)?;
                        buf.clear();
                    }
                    append_run(&mut buf, ls, run_len, sb, fb);
                }
                last_sym = Some(sym);
                run_len = 1;
                n_runs += 1;
            }
        }
        if let Some(ls) = last_sym {
            if buf.len() >= FLUSH_LIMIT {
                file.write_all(&buf).map_err(BuildWriteError::Write)?;
                buf.clear();
            }
            append_run(&mut buf, ls, run_len, sb, fb);
        }
    }
    if !buf.is_empty() {
        file.write_all(&buf).map_err(BuildWriteError::Write)?;
    }
    Ok(BwtSummary {
        sb,
        fb,
        n_runs,
        n_total: n as u64,
    })
}

/// Format a double the way std::cout does with its default precision (6).
pub fn format_cpp_default(x: f64) -> String {
    if x.is_nan() {
        return if x.is_sign_negative() {
            "-nan".to_string()
        } else {
            "nan".to_string()
        };
    }
    if x.is_infinite() {
        return if x.is_sign_negative() { "-inf".to_string() } else { "inf".to_string() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0".to_string() } else { "0".to_string() };
    }
    let abs = x.abs();
    let exp = abs.log10().floor() as i32;
    let precision = 6i32;
    if exp >= -4 && exp < precision {
        // Fixed notation with up to 6 significant digits.
        let decimals = (precision - 1 - exp).max(0) as usize;
        let mut s = format!("{:.*}", decimals, x);
        if s.contains('.') {
            while s.ends_with('0') {
                s.pop();
            }
            if s.ends_with('.') {
                s.pop();
            }
        }
        s
    } else {
        // Scientific notation with 6 significant digits: 1 + 5 decimals.
        let s = format!("{:.*e}", (precision - 1) as usize, x);
        // Rust emits e-5, C++ emits e-05; also strip trailing zeros in mantissa.
        let (mant, exp_str) = s.split_once('e').unwrap();
        let mut mant = mant.to_string();
        if mant.contains('.') {
            while mant.ends_with('0') {
                mant.pop();
            }
            if mant.ends_with('.') {
                mant.pop();
            }
        }
        let exp_num: i32 = exp_str.parse().unwrap();
        format!(
            "{}e{}{:02}",
            mant,
            if exp_num < 0 { '-' } else { '+' },
            exp_num.abs()
        )
    }
}
