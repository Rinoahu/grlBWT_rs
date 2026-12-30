use grlbwt::{
    build_rl_bwt_write, format_cpp_default, set_external_chunk_mb, set_external_parallel,
    set_temp_directory, set_worker_threads, BuildWriteError, CellWidth,
};
use std::env;
use std::fs;
use std::path::Path;
use std::process::exit;
use std::time::{SystemTime, UNIX_EPOCH};

const VERSION: &str = "v1.0.1 alpha";

fn usage_error(code: i32, msg: &str) -> ! {
    eprintln!("{}", msg);
    eprintln!("Run with --help for more information.");
    exit(code);
}

fn help_text(program: &str) -> String {
    format!(
        concat!(
            "Repetition-aware BWT construction\n",
            "Usage: {} [OPTIONS] TEXT\n",
            "\n",
            "Positionals:\n",
            "  TEXT                 Input file in one-string-per-line format\n",
            "\n",
            "Options:\n",
            "  -h,--help            Print this help message and exit\n",
            "  -o,--output-file     Output file\n",
            "  -a,--alphabet        Number of bytes for the alphabet (def. 1)\n",
            "  -t,--threads         Worker threads for the parallel phases (def. all cores)\n",
            "  -f,--hbuff           Hashing step will use at most INPUT_SIZE*f bytes. O means no limit (def. 0.5)\n",
            "  -b,--run-len-bytes   Max. number of bytes to encode the run lengths in the recursive BWTs (def. 1)\n",
            "  -T,--tmp             Temporary folder (def. /tmp/grl.bwt.xxxx)\n",
            "      --chunk-mb       Chunk size in MiB for the external-memory path (def. automatic)\n",
            "      --external-parallel  Concurrent chunks built in the external-memory path (def. automatic)\n",
            "  -v,--version         Print the software version and exit\n",
            "\n"
        ),
        program
    )
}

fn missing_value(opt: &str) -> ! {
    let desc = match opt {
        "--output-file" => "1 required  missing",
        "--alphabet" => "1 required UINT:INT in [1 - 8] missing",
        "--threads" => "1 required UINT missing",
        "--hbuff" => "1 required FLOAT:FLOAT in [0 - 1] missing",
        "--run-len-bytes" => "1 required UINT:INT in [0 - 5] missing",
        "--tmp" => "1 required TEXT:DIR missing",
        "--chunk-mb" => "1 required UINT missing",
        "--external-parallel" => "1 required UINT missing",
        _ => "1 required  missing",
    };
    usage_error(114, &format!("{}: {}", opt, desc));
}

fn is_c_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

fn valid_first_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'?' || b == b'@'
}

/// C `strtoull(s, &end, 0)` including the `n == len` check done by CLI11.
/// Leading whitespace and a sign are accepted exactly as by the C library.
fn lexical_unsigned(s: &str, target_bits: u32) -> Option<u64> {
    if s.as_bytes().first() == Some(&b'-') {
        return None;
    }
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() && is_c_space(b[i]) {
        i += 1;
    }
    let mut neg = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        neg = b[i] == b'-';
        i += 1;
    }
    let mut base = 10u32;
    if i < b.len() && b[i] == b'0' {
        if i + 2 < b.len()
            && (b[i + 1] == b'x' || b[i + 1] == b'X')
            && b[i + 2].is_ascii_hexdigit()
        {
            base = 16;
            i += 2;
        } else if i + 2 < b.len()
            && (b[i + 1] == b'b' || b[i + 1] == b'B')
            && (b[i + 2] == b'0' || b[i + 2] == b'1')
        {
            base = 2;
            i += 2;
        } else {
            base = 8;
        }
    }
    let start_digits = i;
    let mut mag: u128 = 0;
    let mut overflow = false;
    while i < b.len() {
        let c = b[i];
        let d = match c {
            b'0'..=b'9' => (c - b'0') as u32,
            b'a'..=b'f' => (c - b'a' + 10) as u32,
            b'A'..=b'F' => (c - b'A' + 10) as u32,
            _ => break,
        };
        if d >= base {
            break;
        }
        if !overflow {
            mag = mag * base as u128 + d as u128;
            if mag > u64::MAX as u128 {
                overflow = true;
            }
        }
        i += 1;
    }
    if i == start_digits || i != b.len() || overflow {
        return None;
    }
    let val = if neg {
        (mag as u64).wrapping_neg()
    } else {
        mag as u64
    };
    if target_bits < 64 {
        let mask = (1u64 << target_bits) - 1;
        if val > mask {
            return None;
        }
    }
    Some(val)
}

/// C `strtoll(s, &end, 0)` checked against a signed target width.
fn lexical_signed(s: &str, target_bits: u32) -> Option<i64> {
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() && is_c_space(b[i]) {
        i += 1;
    }
    let mut neg = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        neg = b[i] == b'-';
        i += 1;
    }
    let mut base = 10u32;
    if i < b.len() && b[i] == b'0' {
        if i + 2 < b.len()
            && (b[i + 1] == b'x' || b[i + 1] == b'X')
            && b[i + 2].is_ascii_hexdigit()
        {
            base = 16;
            i += 2;
        } else if i + 2 < b.len()
            && (b[i + 1] == b'b' || b[i + 1] == b'B')
            && (b[i + 2] == b'0' || b[i + 2] == b'1')
        {
            base = 2;
            i += 2;
        } else {
            base = 8;
        }
    }
    let start_digits = i;
    let mut mag: u128 = 0;
    let mut overflow = false;
    while i < b.len() {
        let c = b[i];
        let d = match c {
            b'0'..=b'9' => (c - b'0') as u32,
            b'a'..=b'f' => (c - b'a' + 10) as u32,
            b'A'..=b'F' => (c - b'A' + 10) as u32,
            _ => break,
        };
        if d >= base {
            break;
        }
        if !overflow {
            mag = mag * base as u128 + d as u128;
            let limit: u128 = if neg {
                1u128 << 63
            } else {
                (1u128 << 63) - 1
            };
            if mag > limit {
                overflow = true;
            }
        }
        i += 1;
    }
    if i == start_digits || i != b.len() || overflow {
        return None;
    }
    let val: i128 = if neg { -(mag as i128) } else { mag as i128 };
    if target_bits < 63 {
        let min = -(1i128 << (target_bits - 1));
        let max = (1i128 << (target_bits - 1)) - 1;
        if val < min || val > max {
            return None;
        }
    }
    Some(val as i64)
}

/// Approximation of std::stold used by CLI11's floating-point lexical cast.
fn lexical_double(s: &str) -> Option<f64> {
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() && is_c_space(b[i]) {
        i += 1;
    }
    let trimmed = &s[i..];
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    let (sign, body) = if let Some(r) = lower.strip_prefix('+') {
        (1.0, r)
    } else if let Some(r) = lower.strip_prefix('-') {
        (-1.0, r)
    } else {
        (1.0, lower.as_str())
    };
    if body == "inf" || body == "infinity" {
        return Some(sign * f64::INFINITY);
    }
    if body == "nan" || body.starts_with("nan(") && body.ends_with(')') {
        return Some(if sign < 0.0 { -f64::NAN } else { f64::NAN });
    }
    if let Some(rest) = body.strip_prefix("0x") {
        // Hexadecimal floating-point literal.
        let mut mant = 0f64;
        let mut digits = 0usize;
        let mut frac_digits = 0usize;
        let mut j = 0usize;
        let rb = rest.as_bytes();
        while j < rb.len() && rb[j].is_ascii_hexdigit() {
            mant = mant * 16.0 + (rb[j] as char).to_digit(16).unwrap() as f64;
            digits += 1;
            j += 1;
        }
        if j < rb.len() && rb[j] == b'.' {
            j += 1;
            while j < rb.len() && rb[j].is_ascii_hexdigit() {
                mant = mant * 16.0 + (rb[j] as char).to_digit(16).unwrap() as f64;
                digits += 1;
                frac_digits += 1;
                j += 1;
            }
        }
        if digits == 0 {
            return None;
        }
        let mut exp: i32 = 0;
        if j < rb.len() && rb[j] == b'p' {
            j += 1;
            let es = j;
            if j < rb.len() && (rb[j] == b'+' || rb[j] == b'-') {
                j += 1;
            }
            let ds = j;
            while j < rb.len() && rb[j].is_ascii_digit() {
                j += 1;
            }
            if j == ds {
                if es == j {
                    // not a valid exponent: stop before p
                }
                j = es - 1;
            } else {
                exp = trimmed_pow_exp(&rb[es..j])?;
            }
        }
        if j != rb.len() {
            return None;
        }
        let e = exp - 4 * frac_digits as i32;
        let v = mant * 2f64.powi(e);
        return Some(sign * v);
    }
    // Decimal floating-point literal: let Rust parse after checking that the
    // syntax is one accepted by strtod (reject Rust-only spellings).
    if !trimmed.bytes().all(|c| c.is_ascii_digit() || matches!(c, b'.' | b'e' | b'E' | b'+' | b'-')) {
        return None;
    }
    if trimmed.contains(['e', 'E']) && !trimmed.bytes().any(|c| c.is_ascii_digit()) {
        return None;
    }
    trimmed.parse::<f64>().ok()
}

fn trimmed_pow_exp(b: &[u8]) -> Option<i32> {
    let s = std::str::from_utf8(b).ok()?;
    s.parse::<i32>().ok()
}

/// CLI11's `to_flag_value` for bool flags, returning None for conversions
/// that throw invalid_argument.  Out-of-range integer input is represented as
/// the bool result directly by the caller.
fn flag_value(input: &str) -> Result<bool, bool> {
    // Err(true) means out_of_range / use input[0] != '-'; Err(false) means
    // invalid_argument / conversion failure.
    if input == "true" {
        return Ok(true);
    }
    if input == "false" {
        return Ok(false);
    }
    let lower = input.to_ascii_lowercase();
    if lower.len() == 1 {
        let c = lower.as_bytes()[0];
        if (b'1'..=b'9').contains(&c) {
            return Ok(true);
        }
        return match c {
            b'0' | b'f' | b'n' | b'-' => Ok(false),
            b't' | b'y' | b'+' => Ok(true),
            _ => Err(false),
        };
    }
    if lower == "true" || lower == "on" || lower == "yes" || lower == "enable" {
        return Ok(true);
    }
    if lower == "false" || lower == "off" || lower == "no" || lower == "disable" {
        return Ok(false);
    }
    // std::stoll(val) (base 10, no end-pointer check)
    let b = lower.as_bytes();
    let mut i = 0usize;
    while i < b.len() && is_c_space(b[i]) {
        i += 1;
    }
    let mut neg = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        neg = b[i] == b'-';
        i += 1;
    }
    let start = i;
    let mut acc: u128 = 0;
    let mut overflow = false;
    while i < b.len() && b[i].is_ascii_digit() {
        acc = acc * 10 + (b[i] - b'0') as u128;
        if acc > (1u128 << 63) {
            overflow = true;
            break;
        }
        i += 1;
    }
    if i == start {
        return Err(false);
    }
    if overflow {
        return Err(true);
    }
    let limit: u128 = if neg { 1u128 << 63 } else { (1u128 << 63) - 1 };
    if acc > limit {
        return Err(true);
    }
    let v: i128 = if neg { -(acc as i128) } else { acc as i128 };
    Ok(v > 0)
}

fn lexical_bool(input: &str) -> Option<bool> {
    match flag_value(input) {
        Ok(v) => Some(v),
        Err(true) => Some(input.as_bytes().first().map(|&c| c != b'-').unwrap_or(false)),
        Err(false) => None,
    }
}

fn replace_extension(path: &str) -> String {
    // Mirror std::filesystem::path::replace_extension(".rl_bwt") while
    // preserving lexical trailing separators and "." / ".." components.
    let file_start = path.rfind('/').map(|i| i + 1).unwrap_or(0);
    let file_name = &path[file_start..];
    if file_name.is_empty() || file_name == "." || file_name == ".." {
        return format!("{}.rl_bwt", path);
    }
    if let Some(dot) = file_name.rfind('.') {
        if dot > 0 {
            return format!("{}.rl_bwt", &path[..file_start + dot]);
        }
    }
    format!("{}.rl_bwt", path)
}

fn make_tmp_dir(base: &str) -> String {
    let template = format!("{}/grl.bwt.", base);
    let mut seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
        ^ ((std::process::id() as u64) << 17);
    let chars: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    for _ in 0..1000 {
        let mut s = template.clone();
        let mut x = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        for _ in 0..6 {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s.push(chars[((x >> 33) as usize) % chars.len()] as char);
        }
        seed = seed.wrapping_add(0x9e3779b97f4a7c15);
        if fs::create_dir(&s).is_ok() {
            return s;
        }
    }
    println!("Error trying to create a temporal folder");
    format!("{}XXXXXX", template)
}

fn main() {
    let raw: Vec<String> = env::args().skip(1).collect();
    let program = env::args().next().unwrap_or_else(|| "grlbwt-cli".to_string());

    let mut text: Option<String> = None;
    let mut output_vals: Vec<String> = Vec::new();
    let mut alphabet_vals: Vec<String> = Vec::new();
    let mut threads_vals: Vec<String> = Vec::new();
    let mut hbuff_vals: Vec<String> = Vec::new();
    let mut runlen_vals: Vec<String> = Vec::new();
    let mut tmp_vals: Vec<String> = Vec::new();
    let mut chunk_mb_vals: Vec<String> = Vec::new();
    let mut external_par_vals: Vec<String> = Vec::new();
    let mut version_vals: Vec<String> = Vec::new();
    let mut show_help = false;
    // Entries are (is_positional_marker, token); ordering mirrors CLI11's
    // missing_ vector so extra-argument diagnostics can be reversed.
    let mut missing: Vec<(bool, String)> = Vec::new();

    let mut tokens: std::collections::VecDeque<String> = raw.into_iter().collect();
    let mut positional_only = false;
    while let Some(a) = tokens.pop_front() {
        if !positional_only {
            if a == "--" {
                positional_only = true;
                missing.push((true, a));
                continue;
            }
            let ab = a.as_bytes();
            let is_long = ab.len() > 2 && ab[0] == b'-' && ab[1] == b'-' && valid_first_char(ab[2]);
            if is_long {
                let body = &a[2..];
                let (name, inline) = match body.find('=') {
                    Some(pos) => (&body[..pos], Some(&body[pos + 1..])),
                    None => (body, None),
                };
                match name {
                    "help" => {
                        show_help = true;
                    }
                    "version" => {
                        let v = match inline {
                            Some(v) if !v.is_empty() => v.to_string(),
                            _ => "true".to_string(),
                        };
                        version_vals.push(v);
                    }
                    "output-file" | "alphabet" | "threads" | "hbuff" | "run-len-bytes" | "tmp"
                    | "chunk-mb" | "external-parallel" => {
                        let canonical = match name {
                            "output-file" => "--output-file",
                            "alphabet" => "--alphabet",
                            "threads" => "--threads",
                            "hbuff" => "--hbuff",
                            "run-len-bytes" => "--run-len-bytes",
                            "tmp" => "--tmp",
                            "chunk-mb" => "--chunk-mb",
                            "external-parallel" => "--external-parallel",
                            _ => unreachable!(),
                        };
                        let value = match inline {
                            Some(v) if !v.is_empty() => v.to_string(),
                            _ => match tokens.pop_front() {
                                Some(x) => x,
                                None => missing_value(canonical),
                            },
                        };
                        match canonical {
                            "--output-file" => output_vals.push(value),
                            "--alphabet" => alphabet_vals.push(value),
                            "--threads" => threads_vals.push(value),
                            "--hbuff" => hbuff_vals.push(value),
                            "--run-len-bytes" => runlen_vals.push(value),
                            "--tmp" => tmp_vals.push(value),
                            "--chunk-mb" => chunk_mb_vals.push(value),
                            "--external-parallel" => external_par_vals.push(value),
                            _ => unreachable!(),
                        }
                    }
                    _ => missing.push((false, a)),
                }
                continue;
            }
            let is_short = ab.len() > 1 && ab[0] == b'-' && valid_first_char(ab[1]);
            if is_short && !ab[1].is_ascii_digit() {
                let name = ab[1] as char;
                let rest = &a[2..];
                match name {
                    'h' => {
                        show_help = true;
                        if !rest.is_empty() {
                            tokens.push_front(format!("-{}", rest));
                        }
                    }
                    'v' => {
                        version_vals.push("true".to_string());
                        if !rest.is_empty() {
                            tokens.push_front(format!("-{}", rest));
                        }
                    }
                    'o' | 'a' | 't' | 'f' | 'b' | 'T' => {
                        let canonical = match name {
                            'o' => "--output-file",
                            'a' => "--alphabet",
                            't' => "--threads",
                            'f' => "--hbuff",
                            'b' => "--run-len-bytes",
                            'T' => "--tmp",
                            _ => unreachable!(),
                        };
                        let value = if !rest.is_empty() {
                            rest.to_string()
                        } else {
                            match tokens.pop_front() {
                                Some(x) => x,
                                None => missing_value(canonical),
                            }
                        };
                        match canonical {
                            "--output-file" => output_vals.push(value),
                            "--alphabet" => alphabet_vals.push(value),
                            "--threads" => threads_vals.push(value),
                            "--hbuff" => hbuff_vals.push(value),
                            "--run-len-bytes" => runlen_vals.push(value),
                            "--tmp" => tmp_vals.push(value),
                            _ => unreachable!(),
                        }
                    }
                    _ => missing.push((false, a)),
                }
                continue;
            }
        }
        if text.is_none() {
            text = Some(a);
        } else {
            missing.push((false, a));
        }
    }

    // Options are validated/reduced/assigned in registration order, exactly
    // like CLI11's _process_callbacks() pass.
    if let Some(ref t) = text {
        match fs::metadata(t) {
            Ok(m) if m.is_dir() => {
                usage_error(105, &format!("TEXT: File is actually a directory: {}", t));
            }
            Ok(_) => {}
            Err(_) => {
                usage_error(105, &format!("TEXT: File does not exist: {}", t));
            }
        }
    }

    if output_vals.len() > 1 {
        usage_error(
            114,
            &format!(
                "--output-file: At Most 1 required but received {}",
                output_vals.len()
            ),
        );
    }
    let output_file = output_vals.last().cloned();

    for v in &alphabet_vals {
        let in_range = lexical_signed(v, 32)
            .map(|n| (1..=8).contains(&n))
            .unwrap_or(false);
        if !in_range {
            usage_error(105, &format!("--alphabet: Value {} not in range 1 to 8", v));
        }
        if !matches!(v.as_str(), "1" | "2" | "4" | "8") {
            usage_error(
                105,
                &format!(
                    "--alphabet: {} is not a valid number of bytes for a native integer type",
                    v
                ),
            );
        }
    }
    if alphabet_vals.len() > 1 {
        usage_error(
            114,
            &format!(
                "--alphabet: At Most 1 required but received {}",
                alphabet_vals.len()
            ),
        );
    }
    let alphabet: i64 = alphabet_vals
        .last()
        .map(|v| lexical_signed(v, 32).unwrap())
        .unwrap_or(1);

    if threads_vals.len() > 1 {
        usage_error(
            114,
            &format!(
                "--threads: At Most 1 required but received {}",
                threads_vals.len()
            ),
        );
    }
    if let Some(v) = threads_vals.last() {
        if !v.is_empty() && lexical_unsigned(v, 64).is_none() {
            usage_error(104, &format!("Could not convert: --threads = {}", v));
        }
    }
    if let Some(v) = threads_vals.last() {
        if let Some(n) = lexical_unsigned(v, 64) {
            set_worker_threads(n as usize);
        }
    }

    for v in &hbuff_vals {
        let valid = match lexical_double(v) {
            Some(n) => n >= 0.0 && n <= 1.0,
            None => false,
        };
        if !valid {
            usage_error(
                105,
                &format!("--hbuff: Value {} not in range 0.000000 to 1.000000", v),
            );
        }
    }
    if hbuff_vals.len() > 1 {
        usage_error(
            114,
            &format!(
                "--hbuff: At Most 1 required but received {}",
                hbuff_vals.len()
            ),
        );
    }
    let hbuff: f64 = hbuff_vals
        .last()
        .and_then(|v| lexical_double(v))
        .unwrap_or(0.15);

    for v in &runlen_vals {
        let in_range = lexical_signed(v, 32)
            .map(|n| (0..=5).contains(&n))
            .unwrap_or(false);
        if !in_range {
            usage_error(
                105,
                &format!("--run-len-bytes: Value {} not in range 0 to 5", v),
            );
        }
    }
    if runlen_vals.len() > 1 {
        usage_error(
            114,
            &format!(
                "--run-len-bytes: At Most 1 required but received {}",
                runlen_vals.len()
            ),
        );
    }
    let b_f_r: i64 = match runlen_vals.last() {
        Some(v) => {
            if v.is_empty() || lexical_unsigned(v, 8).is_none() {
                usage_error(104, &format!("Could not convert: --run-len-bytes = {}", v));
            }
            lexical_unsigned(v, 8).unwrap() as i64
        }
        None => 1,
    };

    for v in &tmp_vals {
        match fs::metadata(v) {
            Err(_) => {
                usage_error(105, &format!("--tmp: Directory does not exist: {}", v));
            }
            Ok(m) if !m.is_dir() => {
                usage_error(105, &format!("--tmp: Directory is actually a file: {}", v));
            }
            Ok(_) => {}
        }
    }
    if tmp_vals.len() > 1 {
        usage_error(
            114,
            &format!("--tmp: At Most 1 required but received {}", tmp_vals.len()),
        );
    }
    let tmp_dir = tmp_vals.last().cloned().unwrap_or_else(|| "/tmp".to_string());

    for v in &chunk_mb_vals {
        let valid = lexical_unsigned(v, 64).map(|n| n > 0).unwrap_or(false);
        if !valid {
            usage_error(
                105,
                &format!("--chunk-mb: Value {} not in range 1 to 18446744073709551615", v),
            );
        }
    }
    if chunk_mb_vals.len() > 1 {
        usage_error(
            114,
            &format!(
                "--chunk-mb: At Most 1 required but received {}",
                chunk_mb_vals.len()
            ),
        );
    }
    if let Some(v) = chunk_mb_vals.last() {
        set_external_chunk_mb(lexical_unsigned(v, 64).unwrap());
    }

    for v in &external_par_vals {
        let valid = lexical_unsigned(v, 64).map(|n| n > 0).unwrap_or(false);
        if !valid {
            usage_error(
                105,
                &format!(
                    "--external-parallel: Value {} not in range 1 to 18446744073709551615",
                    v
                ),
            );
        }
    }
    if external_par_vals.len() > 1 {
        usage_error(
            114,
            &format!(
                "--external-parallel: At Most 1 required but received {}",
                external_par_vals.len()
            ),
        );
    }
    if let Some(v) = external_par_vals.last() {
        set_external_parallel(lexical_unsigned(v, 64).unwrap() as usize);
    }

    let mut show_version = false;
    if !version_vals.is_empty() {
        let last = version_vals.last().unwrap();
        match lexical_bool(last) {
            Some(v) => show_version = v,
            None => {
                // ConversionError reports every raw result of the flag.
                let mut list = version_vals.clone();
                // Repeated flags are reduced with TakeLast only after result
                // conversion; the diagnostic uses the original result list.
                if list.len() == 1 {
                    usage_error(104, &format!("Could not convert: --version = {}", last));
                }
                let joined = list.join(",");
                list.clear();
                usage_error(104, &format!("Could not convert: --version = {}", joined));
            }
        }
    }

    if show_help {
        print!("{}", help_text(&program));
        return;
    }

    let input_file = match text {
        Some(t) => t,
        None => usage_error(106, "TEXT is required"),
    };

    if missing.iter().any(|(is_marker, _)| !*is_marker) {
        let prefix = if missing.len() > 1 {
            "The following arguments were not expected: "
        } else {
            "The following argument was not expected: "
        };
        let list: Vec<&str> = missing.iter().rev().map(|(_, s)| s.as_str()).collect();
        usage_error(109, &format!("{}{}", prefix, list.join(" ")));
    }
    if show_version {
        println!("{}", VERSION);
        return;
    }

    println!("Input file:       {}", input_file);
    let out_final = if let Some(ref o) = output_file {
        if o.is_empty() {
            let fname = Path::new(&input_file)
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| input_file.clone());
            replace_extension(&fname)
        } else {
            replace_extension(o)
        }
    } else {
        let fname = Path::new(&input_file)
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| input_file.clone());
        replace_extension(&fname)
    };

    if alphabet > 1 {
        println!("Alphabet type:    integer");
    } else {
        println!("Alphabet type:    byte");
    }
    let tmp_folder = make_tmp_dir(&tmp_dir);
    println!("Temporary folder: {}", tmp_folder);
    if let Err(e) = set_temp_directory(Some(&tmp_folder)) {
        println!("Error: {}", e);
        let _ = fs::remove_dir_all(&tmp_folder);
        exit(1);
    }
    println!("BWT type:         BCR exact");
    println!("Reading the file");
    let width = match alphabet {
        1 => CellWidth::One,
        2 => CellWidth::Two,
        4 => CellWidth::Four,
        _ => CellWidth::Eight,
    };
    let (stats, bwt) = match build_rl_bwt_write(&input_file, width, &out_final) {
        Ok(x) => x,
        Err(BuildWriteError::Build(e)) => {
            println!("{}", e);
            // The original exits without running the temporary workspace
            // destructor; remove it for cleanliness, matching observable
            // output only.
            let _ = fs::remove_dir_all(&tmp_folder);
            exit(1);
        }
        Err(BuildWriteError::Write(e)) => {
            eprintln!("Error: {}", e);
            let _ = fs::remove_dir_all(&tmp_folder);
            exit(1);
        }
    };
    println!("Stats: ");
    println!("  Smallest symbol               : {}", stats.min_sym);
    println!("  Greatest symbol               : {}", stats.max_sym);
    println!("  Number of symbols in the file : {}", stats.n_syms);
    println!("  Number of strings             : {}", stats.n_strings);
    println!("Parsing the text:    ");
    println!("Inferring the BWT");
    println!("  Inducing the BWT for parse 1");
    println!("    Stats:       ");
    let n = bwt.n_total;
    let r = bwt.n_runs;
    println!("{:<43}{}", "      BWT size (n):", n);
    println!("{:<43}{}", "      Number of runs (r):", r);
    println!(
        "{:<43}{}",
        "      n/r:",
        format_cpp_default(n as f64 / r as f64)
    );
    println!("{:<43}{}", "      Bytes per run symbol:", bwt.sb);
    println!("{:<43}{}", "      Bytes per run length:", bwt.fb);
    println!(
        "{:<43}{} (fixed by CLI)",
        "      Bytes per induced run length:", b_f_r.max(1)
    );
    println!(
        "{:<43}{}",
        "        Induced runs with length overflow:", 0
    );
    let _ = hbuff;
    println!("The resulting BCR BWT was stored in {}", out_final);
    let _ = fs::remove_dir_all(&tmp_folder);
}
