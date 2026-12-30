## grlBWT : Efficient construction of the BWT using string compression

This repository contains the implementation of **grlBWT**, a linear-time semi-external algorithm for building the BCR BWT
of a string collection. The novelty of grlBWT is that it resorts to compression to maintain the intermediate data of
the BWT construction in compact form. The compact format used by grlBWT reduces working memory and avoids redundant
computations, thus decreasing computing time too.

## Rust implementation (this repository)

This repository also contains a complete, dependency-free Rust rewrite of grlBWT.
It produces byte-identical `.rl_bwt` output to the C++ implementation, with no
external crates and no C/C++ code in the build.

### Source layout

The Rust sources live in `src/` of this repository:

| Path | Contents |
|---|---|
| `src/lib.rs` | The whole library: BCR-BWT construction (SA-IS with a compact/LCP-free pipeline), disk-backed suffix array and external-memory chunked SA-IS/merge path for single-byte alphabets, run-length writer, `.rl_bwt` reader/writer |
| `src/bin/grlbwt-cli.rs` | `grlbwt-cli` — command-line frontend (CLI-compatible flags with the C++ tool) |
| `src/bin/reverse_bwt.rs` | `reverse_bwt` — decode strings back from a `.rl_bwt` file |
| `src/bin/grl2plain.rs` | `grl2plain` — dump the BWT in plain (uncompressed) form |
| `src/bin/grlbwt2rle.rs` | `grlbwt2rle` — dump the BWT as run-length pairs |
| `src/bin/split_runs.rs` | `split_runs` — split `.rl_bwt` into per-run records |
| `src/bin/bwt_stats.rs` | `bwt_stats` — statistics about a `.rl_bwt` file |

Absolute path of this checkout: `/home/cc/tmp/oc_grlBWT/repo` (sources under `/home/cc/tmp/oc_grlBWT/repo/src/`).

### Prerequisites

* Rust toolchain (edition 2021). Built and tested with `rustc 1.93.1` / `cargo 1.93.1`.
  Any reasonably recent stable toolchain works; there are **no external crate dependencies**.
* The C++ build (CMake, C++17, SDSL-lite) is *not* needed for the Rust binaries.

### Installation / build

```bash
cd /home/cc/tmp/oc_grlBWT/repo
cargo build --release
```

Binaries are written to `target/release/` (e.g. `target/release/grlbwt-cli`).
No network access is required; `cargo build --release` resolves everything from the local toolchain.

### Running

```bash
./target/release/grlbwt-cli sample_file.txt -o sample_file     # writes sample_file.rl_bwt
./target/release/grlbwt-cli --help                             # full option list
./target/release/grlbwt-cli --version
```

`sample_file.txt` must follow the same format as the C++ tool: a concatenation of strings,
each terminated by the same separator byte, which must be the smallest symbol in the alphabet
(e.g. one string per line for plain ASCII text, with newline `0x0a` as the separator).

Useful flags:

| Flag | Meaning |
|---|---|
| `-o, --output-file` | Output prefix; the `.rl_bwt` extension is appended/replaced |
| `-a, --alphabet` | Cell width in bytes: `1`, `2`, `4`, `8` (default `1`) |
| `-t, --threads` | Worker threads for the parallel phases (default: all available cores, capped at 32). The L/S induction sweeps remain sequential, and the output is identical for every thread count; unlike the C++ `-t`, this flag does not imply a different parse strategy |
| `-b, --run-len-bytes` | Max bytes per run-length field (1-5, default 1). Parsed for CLI compatibility; the induction phase is not used |
| `-f, --hbuff` | Accepted for CLI compatibility; no effect (there is no hash-table parsing step) |
| `-T, --tmp` | Base directory for the temporary workspace and temporary suffix-array files (default `/tmp`); the workspace folder is created and removed by the CLI, and temporary files are placed inside it |
| `--chunk-mb` | Target chunk size in MiB for the external-memory path (default `1024`). The requested value is honored; chunks above 4 GiB use 64-bit indices and 8-byte run records. Takes precedence over `GRLBWT_EXTERNAL_CHUNK_MB`; ignored by non-external paths |
| `--external-parallel` | Number of chunks built concurrently in the external-memory path (1-32, default `1`; takes precedence over `GRLBWT_EXTERNAL_PARALLEL`) |

Parallelism: inputs of at least 1 MiB run these phases on scoped worker threads
(at most 32): parallel positional reads for large regular input files; the input
statistics scan and the byte-scan/remap pass (run initially and again after
recursion); the right-to-left S/L and LMS flag pass; bucket counting with a
single shared counter buffer (capped at 64 MiB); LMS naming over suffix-array
chunks plus the sequential chunk-boundary merge; seed preparation, where helper
threads compute `select_lms_position` chunks through a bounded channel while the
main thread performs the order-sensitive bucket scatter; and BWT run encoding in
parallel chunks, with boundary runs merged sequentially when writing. The L/S
induction sweeps themselves, the recursion control, and the final file write
remain sequential. All parallel reductions are exact integer operations and
chunk boundaries are merged in the original order, so the `.rl_bwt` output is
byte-identical for any thread count (verified against the single-threaded path
and the C++ reference on randomized differential tests and the 100 Mbp benchmark
input). Override the thread count with either `-t N` or the `GRLBWT_THREADS`
environment variable (`-t` wins). Set it to `1` to force the single-threaded
path.

### External-memory byte collections

For regular single-byte (`-a 1`) inputs larger than 2,147,483,647 bytes, and for
smaller byte inputs when `GRLBWT_FORCE_EXTERNAL=1` is set, the builder switches to
an external-memory collection path. It streams the input in separator-aligned
chunks (default target: 1024 MiB; `--chunk-mb N` or
`GRLBWT_EXTERNAL_CHUNK_MB=N` overrides the target with the requested value
honored, and the CLI option takes precedence; a single line longer than the
target is still kept in one chunk), builds each chunk's local BCR suffix array
with the same SA-IS machinery, and writes local suffix positions to temporary
run files in the `-T` workspace (4 bytes per suffix, or 8 bytes for a chunk
larger than 4 GiB). It then loads the original text into memory and performs a
look-ahead k-way merge of the sorted runs, streaming the final `.rl_bwt` directly
to the output file. By default one chunk is built at a time
(`--external-parallel N` or `GRLBWT_EXTERNAL_PARALLEL=N` overrides the batch
count, with the CLI option taking precedence); the output is
byte-identical for every thread count, chunk size, and parallel batch size.
Chunk SA-IS arrays stay in memory, and temporary run files require at least
`4 * input_length` bytes of free space in the `-T` filesystem (2.23 TB for the
558,079,148,823-byte `core_nt_0.fsa`), or `8 * input_length` bytes when a
requested chunk can exceed 4 GiB. The
final merge keeps the raw input in memory plus small run-reader/output buffers
(about `input_length + clamp(input_length/16, 64 MiB, 2 GiB)` — 534,273 MiB for
that file — but this is no longer compared with available memory and does not
reject the build). The output itself may require several TB depending on run
count and run-length width (for random DNA, roughly 6 bytes per run with a
5-byte run length), so reserve space on both the output filesystem and the `-T`
filesystem. Temporary run files are removed on success and on build errors. At
the 1024 MiB default, the 558 GB file produces about 545 chunk run files; ensure
`ulimit -n` permits that many open files during the merge.

Environment variables understood by the Rust build (all optional):

* `GRLBWT_PROFILE=1` — print per-phase timing and peak-RSS markers to stderr.
* `GRLBWT_FORCE_DISK_SA=1` — force the disk-backed suffix array path (used for
  testing the memory-frugal path on small inputs).
* `GRLBWT_FORCE_U64_SA=1` — force the 64-bit suffix-array representation even on
  small inputs (used to test the large-input code path).
* `GRLBWT_FORCE_EXTERNAL=1` — force the external-memory byte-collection path on
  smaller byte inputs (used for differential testing against the default path).
* `GRLBWT_EXTERNAL_CHUNK_MB=N` — target chunk size in MiB for the external path
  (`N > 0`; default 1024). The CLI `--chunk-mb N` option sets the same value and
  takes precedence over this environment variable; requested values are honored
  (chunks above 4 GiB use 64-bit indices and 8-byte run records).
* `GRLBWT_EXTERNAL_PARALLEL=N` — number of chunks built concurrently in the
  external path (1-32; default 1). The CLI `--external-parallel N` option sets
  the same value and takes precedence over this environment variable.
* `GRLBWT_THREADS=N` — number of worker threads for the parallel phases
  (a positive value up to 32; default: available parallelism, capped at 32).
  The CLI `-t/--threads` option sets the same count.

Memory behavior: for single-byte inputs up to 2,147,483,647 bytes with at least
50,000,000 symbols (or when `GRLBWT_FORCE_DISK_SA=1` is set), the suffix array is
held in a temporary file (`grlbwt_rs_<pid>_<id>.sa` in the selected temporary
directory, removed on exit) through a small paged cache, so peak memory stays
near the C++ implementation's footprint. Smaller inputs build the suffix array
fully in memory. Regular single-byte inputs above 2,147,483,647 bytes use the
external-memory path above, which holds one chunk (times the parallel batch) or
the final text in RAM rather than a full `u64` suffix array. Temporary files are
removed when the program exits or when a build error unwinds the disk-backed
suffix array or the external run files.

Large-input support and defensive checks: suffix-array indices use 32-bit entries for
inputs up to 2,147,483,647 bytes and switch automatically to 64-bit entries above that
on the full in-memory/disk path (used by the `-a 2/4/8` general path and forced
modes), including the on-disk suffix-array format, parallel naming tags, bucket
cursors and BWT encoding. Regular byte inputs above that threshold take the
external-memory path instead, so there is no 4 GiB (`u32`) input-size limit; the
only size limits are the platform's `usize` range, temporary/output filesystem
space, and what the machine can actually allocate. The Rust version does not
compare an estimated RAM requirement against available memory and does not reject
inputs on that basis; if the machine lacks the RAM needed for a chosen path,
allocation fails or the OS may terminate the process. The builder still stats the
input before allocating and checks temporary-directory space:
full disk-backed operation requires space for 1.5 index arrays (6 bytes/input
with 32-bit entries and 12 bytes/input with 64-bit entries), and the external path
requires `4 * input_length` bytes, or `8 * input_length` when the configured
chunk size can produce chunks above 4 GiB. Input and temporary-buffer allocations use fallible
`try_reserve` paths where applicable. Temporary suffix-array/run-file read/write
failures (e.g. a full disk) are returned as `BuildWriteError` values, as are I/O
failures from the parallel naming, seed-preparation, and BWT-writer workers;
`DiskSa` and external run guards clean up their temp files on failure. The
C++-compatible general path for `-a 2/4/8` remains an in-memory `u64`/`usize`
implementation and is therefore intended for smaller inputs. Library users can
call `set_temp_directory(Some(path))` to select the temporary directory
programmatically (the CLI does this for `-T`); `None` restores the platform
default (`TMPDIR`).

### Verification

The Rust output is byte-identical to the C++ output (`SHA-256` match on the 100 Mbp
benchmark input and the test-data inputs; see `../BENCHMARK.md` for the full
comparison, including timing and peak RSS on this machine). The external-memory path is
verified against the default path on randomized and adversarial inputs, forced 1 MiB
chunking, all thread counts, parallel chunk batches, invalid inputs, and `-t 4` on the
100 Mbp input (`ac854a52...`). Differential fuzz-testing against the C++ binary (random
inputs, in-memory, disk-backed, and external paths) is part of the development workflow.

## Third-party libraries

1. [SDSL-lite](https://github.com/simongog/sdsl-lite)
2. [xxHash](https://github.com/Cyan4973/xxHash)
3. [CLI11](https://github.com/CLIUtils/CLI11)

## Prerequisites

1. C++ >= 17
2. CMake >= 3.7
3. SDSL-lite

The xxHash and CLI11 libraries are already included in the source files of this repository. The SDSL-lite has to be installed beforehand.
However, we include a CMake module that will search for its local
installation. No need to indicate the path during the compilation.

## Installation

Clone repository, enter the project folder and execute the following commands:

```
mkdir build
cd build
cmake ..
make
```

## Example execution

```
./grlbwt sample_file.txt
```

## Input 

Our tool currently assumes the input is a concatenated collection of one or more strings, where every string ends with
the same separator symbol. The only restriction on the separator is that it has be the smallest symbol in the input's
alphabet.

For collections of ASCII characters (i.e, regular text, DNA, protein, etc), inputs in one-string-per-line format should
work just fine. 

Notice that, when the collection has only one string, grlBWT produces the standard BWT. Still, one can produce the standard
BWT of a multi-string collection by tweaking the input as follows: concatenate all the strings separated 
by a special symbol (any). Then append another special symbol at the end of the resulting string, which in this case, has to be
the smallest in the alphabet.

### Inputs with integer alphabets

grlBWT assumes by default that the input has a byte alphabet (<256 symbols). However, it is also possible to build the
BCR BWT of a collection that has an arbitrarily large integer alphabet by using the ``-a/--alphabet`` parameter. 

In this case, the program expects the collection to be encoded in a serialized integer vector (the restrictions
on the separator symbol remain the same). The value for ``-a`` tells the program the native integer type
the input uses. These are all the possible values:

* 1 : 1-byte cells (uint8_t)
* 2 : 2-byte cells (uint16_t)
* 4 : 4-byte cells (uint32_t)
* 8 : 8-byte cells (uint64_t)

For instance, if your collection has an alphabet of *at most* $2^{16} = 65536$ symbols, then store it using 2-byte cells
(i.e., short integers) and run grlBWT as:

```
./grlbwt sample_file.txt -a 2
```

**Disclaimer**: the performance of grlBWT has not been extensively tested in inputs with integer alphabets. From a practical point of view,
the algorithms makes non difference between byte and integer alphabets, but bugs can always be present.

## Output

Our tool outputs the BCR BWT as a run-length compressed array. Concretely, it produces a sequence of equal-symbol runs
encoded as pairs $(a,\ell)$, where $a$ is the run symbol and $\ell$ is its length. We represent the run symbols and the run
lengths using cells of different widths to reduce space usage. The width for the symbols is the smallest number of bytes
that fits the alphabet. On the other hand, the width for the lengths is the smallest number of bytes that fits the
length of the longest equal-symbol run in the BCR BWT.

## Reversing the BCR BWT to the original text (only byte alphabet)

If you want to print the original strings, please use the ``reverse_bwt`` binary:

```
./reverse_bwt sample_file.txt.rl_bwt reversed_strings.txt 10
```

This command will store the first 10 strings of the original input in the file ``reversed_strings``. If you don't specify
a number of strings, the script will decompress all the strings.

## Store the output BCR BWT in other formats (only byte alphabet)  

The output of our tool is in a custom run-length-encoded format. However, you can easily transform it to
plain format.  

```
./grl2plain sample_file.txt.rl_bwt sample_file_bwt_plain.txt 
```

It is also possible to have the BWT in standard run-length-encoding:

```
./grl2rle sample_file.txt.rl_bwt sample_file_bwt_plain.rle 
```

The file `sample_file_bwt_plain.rle` is a sequence of pairs $(a_1, \ell_1), \ldots , (a_r, \ell_r)$ that encodes the 
$r$ runs of the BCR BWT. Each pair $(a_i, \ell_i)$ uses 16 bytes, 8 for $a_i$ and 8 for $\ell_i$. 

## Multithreading

Our algorithm has a hashing step that supports multithreading to some extent. If you want to use it, pass the parameter
`-t` to the execution of grlBWT.

## Controlling the space usage of the runs

Our algorithm produces partial BCR BWTs so that each new BWT induces the next one. A relevant issue in this scheme is how to
encode the runs of those BWTs. Our default strategy is as follows: if a BWT has an alphabet of length sigma and the longest
run has l symbols, then we use ceil(log(sigma))+ ceil(log(2)) bits for every run. However, in most of the cases, this
value is an overestimation. In non-repetitive instances,
over ~97% of the runs are shorter than 256 (1 byte). This percentage might decrease to 80-60% in highly repetitive datasets,
but ~95% of the run lengths still fit two bytes. In contrast, the number of bytes to encode l can easily exceed the 4 bytes
in any kind of dataset.

We now have an alternative strategy to control the space usage of the runs. You can pass a fix value x (1-4) by the command
line (`-b` parameter) to tell our method that it can't use more than x bytes to encode run lengths. The algorithm will keep the runs with overflow
in a separate data structure. In most of the cases, choosing 1 or 2 should greatly reduce the space usage
during the induction of the BWTs, with almost not impact in the performance.


The general rule is simple: 

- non-repetitive input = `-b 1`
- highly repetitive input = `-b 2`
- insanely repetitive and massive input = `-b 3` (we suppose, but we haven't found an input for this)
- you don't know if the input is repetitive = don't use `-b`. The algorithm will use the default strategy

Example:

```
./grlbwt ../tests/sample_file.txt -b 1
```

If you chose a bad number, don't worry, it won't crash. It might run a bit slower or use more RAM than
it actually needed.

## How to cite

Please use the following bibtex entry to cite this repository:

```tex
@article{di23eff,
  title={Efficient construction of the BWT for repetitive text using string compression},
  author={D{\'\i}az-Dom{\'\i}nguez, Diego and Navarro, Gonzalo},
  journal={Information and Computation},
  volume={294},
  pages={105088},
  year={2023}
}
```

## Bugs

This tool still contains experimental code, so you will probably find bugs. Please report them in this repository.

## Author

This implementation was written by [Diego Díaz](https://github.com/ddiazdom) .
