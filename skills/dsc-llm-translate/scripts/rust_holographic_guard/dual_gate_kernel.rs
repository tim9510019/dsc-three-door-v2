//! Module XII Zero-Dependency Rust C-ABI Kernel for Dual-Gate & Holographic C2 Integrity
//! Arithmetic over Mersenne Prime P = 2^61 - 1 (2305843009213693951).
//! Lossless 48-bit FP16x3 packing ensures every data word is strictly < P,
//! allowing exact bit-for-bit MDS Reed-Solomon / Vandermonde self-healing and
//! O(dim) snapshot-free bidirectional rollback.

use std::slice;

pub const P: u64 = (1u64 << 61) - 1;
pub const GEN: u64 = 3; // Primitive base; 3^i < P cleanly for i <= 38 without wraparound collisions

#[inline(always)]
pub fn mod_add(a: u64, b: u64) -> u64 {
    let s = a + b;
    if s >= P { s - P } else { s }
}

#[inline(always)]
pub fn mod_sub(a: u64, b: u64) -> u64 {
    if a >= b { a - b } else { P - b + a }
}

#[inline(always)]
pub fn mod_mul(a: u64, b: u64) -> u64 {
    let prod = (a as u128) * (b as u128);
    let lo = (prod as u64) & P;
    let hi = (prod >> 61) as u64;
    let s = lo + hi;
    if s >= P { s - P } else { s }
}

#[inline]
pub fn mod_pow(mut base: u64, mut exp: u64) -> u64 {
    let mut res: u64 = 1;
    base %= P;
    while exp > 0 {
        if (exp & 1) == 1 {
            res = mod_mul(res, base);
        }
        base = mod_mul(base, base);
        exp >>= 1;
    }
    res
}

#[inline(always)]
pub fn mod_inv(a: u64) -> u64 {
    if a == 0 {
        return 0;
    }
    mod_pow(a, P - 2)
}

/// Cayley compactification in GF(P): C(u) = 2u / (1 + u^2) mod P (singularity-free when 1 + u^2 != 0).
#[inline]
pub fn cayley_compactify_u128_inner(x: u128) -> u64 {
    let u = (x % (P as u128)) as u64;
    let u2 = mod_mul(u, u);
    let denom = mod_add(1, u2);
    if denom == 0 {
        return 0;
    }
    let num = mod_mul(2, u);
    mod_mul(num, mod_inv(denom))
}

/// Deterministic keystream generator (SplitMix64-based) for zero-allocation blinding pads.
pub struct DeterministicStream {
    seed: u64,
}

impl DeterministicStream {
    #[inline]
    pub fn new(seed: u64) -> Self {
        Self { seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.seed = self.seed.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_mod_p(&mut self) -> u64 {
        self.next_u64() & P
    }

    #[inline]
    pub fn pad_for_step(&self, step: u64, idx: usize) -> u64 {
        let mut st = self.seed
            ^ step.wrapping_mul(0xD6E8FEB86659FD93)
            ^ ((idx as u64).wrapping_mul(0xA5A3564E27F8862D));
        st = (st ^ (st >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        st = (st ^ (st >> 27)).wrapping_mul(0x94D049BB133111EB);
        (st ^ (st >> 31)) & P
    }
}

/// Solve small k x k linear system A * x = b over GF(P). Returns 0 on success, -1 if singular.
pub fn solve_linear_mod(n: usize, a_flat: &mut [u64], b: &mut [u64], x_out: &mut [u64]) -> i32 {
    for col in 0..n {
        let mut piv = col;
        while piv < n && (a_flat[piv * n + col] % P) == 0 {
            piv += 1;
        }
        if piv == n {
            return -1;
        }
        if piv != col {
            for c in col..n {
                a_flat.swap(col * n + c, piv * n + c);
            }
            b.swap(col, piv);
        }
        let inv_p = mod_inv(a_flat[col * n + col]);
        for c in col..n {
            a_flat[col * n + c] = mod_mul(a_flat[col * n + c], inv_p);
        }
        b[col] = mod_mul(b[col], inv_p);

        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = a_flat[row * n + col];
            if factor == 0 {
                continue;
            }
            for c in col..n {
                let sub = mod_mul(factor, a_flat[col * n + c]);
                a_flat[row * n + c] = mod_sub(a_flat[row * n + c], sub);
            }
            let sub_b = mod_mul(factor, b[col]);
            b[row] = mod_sub(b[row], sub_b);
        }
    }
    for i in 0..n {
        x_out[i] = b[i] % P;
    }
    0
}

/// Module XII Reversible Dual-Channel Holographic Kernel (for branching execution & rollback).
pub struct BidirectionalHolographicKernel {
    pub dim: usize,
    pub seed: u64,
    pub step: u64,
    pub ch_a: Vec<u64>,
    pub ch_b: Vec<u64>,
    pub syn_a: [u64; 4], // 4 Vandermonde parity syndromes per channel (t=2 healing)
    pub syn_b: [u64; 4],
    pub eval_pts: Vec<u64>,
}

impl BidirectionalHolographicKernel {
    pub fn new(dim: usize, seed: u64) -> Self {
        let mut st = DeterministicStream::new(seed ^ 0x123456789ABCDEF0);
        let mut ch_a = Vec::with_capacity(dim);
        let mut ch_b = Vec::with_capacity(dim);
        let mut eval_pts = Vec::with_capacity(dim);
        let mut cur_g: u64 = 1;
        for _ in 0..dim {
            ch_a.push(st.next_mod_p());
            ch_b.push(st.next_mod_p());
            eval_pts.push(cur_g);
            cur_g = mod_mul(cur_g, GEN);
        }
        let mut k = Self {
            dim,
            seed,
            step: 0,
            ch_a,
            ch_b,
            syn_a: [0; 4],
            syn_b: [0; 4],
            eval_pts,
        };
        k.recompute_syndromes();
        k
    }

    #[inline]
    fn compute_4_syndromes(data: &[u64], eval_pts: &[u64]) -> [u64; 4] {
        let mut syn = [0u64; 4];
        for (i, &val_raw) in data.iter().enumerate() {
            let val = val_raw % P;
            let x = eval_pts[i];
            let x2 = mod_mul(x, x);
            let x3 = mod_mul(x2, x);
            syn[0] = mod_add(syn[0], val);
            syn[1] = mod_add(syn[1], mod_mul(val, x));
            syn[2] = mod_add(syn[2], mod_mul(val, x2));
            syn[3] = mod_add(syn[3], mod_mul(val, x3));
        }
        syn
    }

    pub fn recompute_syndromes(&mut self) {
        self.syn_a = Self::compute_4_syndromes(&self.ch_a, &self.eval_pts);
        self.syn_b = Self::compute_4_syndromes(&self.ch_b, &self.eval_pts);
    }

    pub fn execute_step(&mut self, da: &[u64], db: &[u64]) -> u64 {
        let next_step = self.step + 1;
        let stream = DeterministicStream::new(self.seed);
        for i in 0..self.dim {
            let pa = stream.pad_for_step(next_step, i);
            let pb = stream.pad_for_step(next_step, i + self.dim);
            let va = mod_add(da[i] % P, pa);
            let vb = mod_add(db[i] % P, pb);
            self.ch_a[i] = mod_add(self.ch_a[i], va);
            self.ch_b[i] = mod_add(self.ch_b[i], vb);
        }
        self.step = next_step;
        self.recompute_syndromes();
        self.step
    }

    pub fn self_rollback_step(&mut self, da: &[u64], db: &[u64]) -> u64 {
        if self.step == 0 {
            return 0;
        }
        let cur_step = self.step;
        let stream = DeterministicStream::new(self.seed);
        for i in 0..self.dim {
            let pa = stream.pad_for_step(cur_step, i);
            let pb = stream.pad_for_step(cur_step, i + self.dim);
            let va = mod_add(da[i] % P, pa);
            let vb = mod_add(db[i] % P, pb);
            self.ch_a[i] = mod_sub(self.ch_a[i], va);
            self.ch_b[i] = mod_sub(self.ch_b[i], vb);
        }
        self.step -= 1;
        self.recompute_syndromes();
        self.step
    }

    pub fn bidirectional_self_heal(&mut self) -> i32 {
        let r_a = heal_u64_with_syndromes(&mut self.ch_a, &self.syn_a, &self.eval_pts);
        if r_a < 0 {
            return -1;
        }
        let r_b = heal_u64_with_syndromes(&mut self.ch_b, &self.syn_b, &self.eval_pts);
        if r_b < 0 {
            return -1;
        }
        r_a + r_b
    }
}

/// Peterson-Gorenstein-Zierler / Vandermonde t=2 error locator + healer in GF(P).
/// Returns: 0 (clean), 1 (1 word healed), 2 (2 words healed), -1 (>2 corruptions / unrecoverable).
#[inline]
pub fn heal_u64_with_syndromes(data: &mut [u64], anchor_syn: &[u64; 4], eval_pts: &[u64]) -> i32 {
    let n = data.len();
    let cur = BidirectionalHolographicKernel::compute_4_syndromes(data, eval_pts);
    let s0 = mod_sub(cur[0], anchor_syn[0]);
    let s1 = mod_sub(cur[1], anchor_syn[1]);
    let s2 = mod_sub(cur[2], anchor_syn[2]);
    let s3 = mod_sub(cur[3], anchor_syn[3]);

    if s0 == 0 && s1 == 0 && s2 == 0 && s3 == 0 {
        return 0;
    }

    // Check 1-error condition: s1^2 == s0*s2 and s2^2 == s1*s3 (mod P)
    let det12 = mod_sub(mod_mul(s1, s1), mod_mul(s0, s2));
    let det23 = mod_sub(mod_mul(s2, s2), mod_mul(s1, s3));
    if det12 == 0 && det23 == 0 && s0 != 0 {
        let x_loc = mod_mul(s1, mod_inv(s0));
        if let Some(pos) = eval_pts.iter().position(|&pt| pt == x_loc) {
            let orig = mod_sub(data[pos] % P, s0);
            data[pos] = orig;
            let ver = BidirectionalHolographicKernel::compute_4_syndromes(data, eval_pts);
            if ver == *anchor_syn {
                return 1;
            }
        }
        return -1;
    }

    // 2-error PGZ solver: det = s1^2 - s0*s2 != 0
    if det12 == 0 {
        return -1;
    }
    // Solve:
    //   s1 * L1 + s0 * L2 = -s2
    //   s2 * L1 + s1 * L2 = -s3
    let mut a = [s1, s0, s2, s1];
    let mut b = [mod_sub(0, s2), mod_sub(0, s3)];
    let mut l_vec = [0u64; 2];
    if solve_linear_mod(2, &mut a, &mut b, &mut l_vec) != 0 {
        return -1;
    }
    let l1 = l_vec[0];
    let l2 = l_vec[1];

    // Find roots in eval_pts: X^2 + L1 * X + L2 == 0 mod P
    let mut roots: [usize; 2] = [0; 2];
    let mut root_cnt: usize = 0;
    for (idx, &x) in eval_pts.iter().enumerate() {
        let val = mod_add(mod_add(mod_mul(x, x), mod_mul(l1, x)), l2);
        if val == 0 {
            if root_cnt >= 2 {
                return -1;
            }
            roots[root_cnt] = idx;
            root_cnt += 1;
        }
    }
    if root_cnt != 2 {
        return -1;
    }

    let i1 = roots[0];
    let i2 = roots[1];
    let x1 = eval_pts[i1];
    let x2 = eval_pts[i2];
    let dx = mod_sub(x2, x1);
    if dx == 0 {
        return -1;
    }
    let e2 = mod_mul(mod_sub(s1, mod_mul(s0, x1)), mod_inv(dx));
    let e1 = mod_sub(s0, e2);

    data[i1] = mod_sub(data[i1] % P, e1);
    data[i2] = mod_sub(data[i2] % P, e2);

    let ver = BidirectionalHolographicKernel::compute_4_syndromes(data, eval_pts);
    if ver == *anchor_syn && n > i2 {
        2
    } else {
        -1
    }
}

/// Zero-copy MDS Page Guard for an arbitrary slice of N <= 32 u64 words (48-bit FP16x3 packed).
/// Stores ONLY 4 u64 syndromes (32 bytes) per sealed page — never duplicates tensor weights/state.
pub struct HolographicPageGuard {
    pub n_words: usize,
    pub eval_pts: Vec<u64>,
    pub anchor_syn: [u64; 4],
    pub sealed: bool,
}

impl HolographicPageGuard {
    pub fn new(n_words: usize) -> Self {
        let mut eval_pts = Vec::with_capacity(n_words);
        let mut g: u64 = 1;
        for _ in 0..n_words {
            eval_pts.push(g);
            g = mod_mul(g, GEN);
        }
        Self {
            n_words,
            eval_pts,
            anchor_syn: [0; 4],
            sealed: false,
        }
    }

    pub fn seal(&mut self, data: &[u64]) {
        self.anchor_syn = BidirectionalHolographicKernel::compute_4_syndromes(data, &self.eval_pts);
        self.sealed = true;
    }

    pub fn verify_heal(&self, data: &mut [u64]) -> i32 {
        if !self.sealed {
            return 0;
        }
        heal_u64_with_syndromes(data, &self.anchor_syn, &self.eval_pts)
    }
}

// ================================
// C-ABI Exports (ctypes compatible)
// ================================

#[no_mangle]
pub extern "C" fn rust_cayley_compactify_u128(x_hi: u64, x_lo: u64) -> u64 {
    let x = ((x_hi as u128) << 64) | (x_lo as u128);
    cayley_compactify_u128_inner(x)
}

#[no_mangle]
pub extern "C" fn rust_kernel_create(dim: usize, seed: u64) -> *mut BidirectionalHolographicKernel {
    let boxed = Box::new(BidirectionalHolographicKernel::new(dim, seed));
    Box::into_raw(boxed)
}

#[no_mangle]
pub unsafe extern "C" fn rust_kernel_free(ptr: *mut BidirectionalHolographicKernel) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn rust_kernel_step_count(ptr: *const BidirectionalHolographicKernel) -> u64 {
    if ptr.is_null() { return 0; }
    (*ptr).step
}

#[no_mangle]
pub unsafe extern "C" fn rust_kernel_execute_step(
    ptr: *mut BidirectionalHolographicKernel,
    da_ptr: *const u64,
    db_ptr: *const u64,
    len: usize,
) -> u64 {
    if ptr.is_null() || da_ptr.is_null() || db_ptr.is_null() { return 0; }
    let k = &mut *ptr;
    if len < k.dim { return 0; }
    let da = slice::from_raw_parts(da_ptr, k.dim);
    let db = slice::from_raw_parts(db_ptr, k.dim);
    k.execute_step(da, db)
}

#[no_mangle]
pub unsafe extern "C" fn rust_kernel_rollback_step(
    ptr: *mut BidirectionalHolographicKernel,
    da_ptr: *const u64,
    db_ptr: *const u64,
    len: usize,
) -> u64 {
    if ptr.is_null() || da_ptr.is_null() || db_ptr.is_null() { return 0; }
    let k = &mut *ptr;
    if len < k.dim { return 0; }
    let da = slice::from_raw_parts(da_ptr, k.dim);
    let db = slice::from_raw_parts(db_ptr, k.dim);
    k.self_rollback_step(da, db)
}

#[no_mangle]
pub unsafe extern "C" fn rust_kernel_self_heal(ptr: *mut BidirectionalHolographicKernel) -> i32 {
    if ptr.is_null() { return -1; }
    (*ptr).bidirectional_self_heal()
}

#[no_mangle]
pub unsafe extern "C" fn rust_kernel_read_state(
    ptr: *const BidirectionalHolographicKernel,
    out_a: *mut u64,
    out_b: *mut u64,
    len: usize,
) -> i32 {
    if ptr.is_null() || out_a.is_null() || out_b.is_null() { return -1; }
    let k = &*ptr;
    if len < k.dim { return -1; }
    let dst_a = slice::from_raw_parts_mut(out_a, k.dim);
    let dst_b = slice::from_raw_parts_mut(out_b, k.dim);
    dst_a.copy_from_slice(&k.ch_a);
    dst_b.copy_from_slice(&k.ch_b);
    0
}

#[no_mangle]
pub unsafe extern "C" fn rust_kernel_inject_fault(
    ptr: *mut BidirectionalHolographicKernel,
    channel: i32,
    idx: usize,
    xor_mask: u64,
) -> i32 {
    if ptr.is_null() { return -1; }
    let k = &mut *ptr;
    if idx >= k.dim { return -1; }
    if channel == 0 {
        k.ch_a[idx] = (k.ch_a[idx] ^ xor_mask) % P;
    } else {
        k.ch_b[idx] = (k.ch_b[idx] ^ xor_mask) % P;
    }
    0
}

#[no_mangle]
pub extern "C" fn rust_page_guard_create(n_words: usize) -> *mut HolographicPageGuard {
    Box::into_raw(Box::new(HolographicPageGuard::new(n_words)))
}

#[no_mangle]
pub unsafe extern "C" fn rust_page_guard_free(ptr: *mut HolographicPageGuard) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn rust_page_guard_seal_u64(
    ptr: *mut HolographicPageGuard,
    data_ptr: *const u64,
    len: usize,
) -> i32 {
    if ptr.is_null() || data_ptr.is_null() { return -1; }
    let g = &mut *ptr;
    if len != g.n_words { return -1; }
    let data = slice::from_raw_parts(data_ptr, len);
    g.seal(data);
    0
}

#[no_mangle]
pub unsafe extern "C" fn rust_page_guard_verify_heal_u64(
    ptr: *const HolographicPageGuard,
    data_ptr: *mut u64,
    len: usize,
) -> i32 {
    if ptr.is_null() || data_ptr.is_null() { return -1; }
    let g = &*ptr;
    if len != g.n_words { return -1; }
    let data = slice::from_raw_parts_mut(data_ptr, len);
    g.verify_heal(data)
}

/// Batched multi-page C-ABI seal (one FFI transition for all L layers).
#[no_mangle]
pub unsafe extern "C" fn rust_batch_page_guard_seal_u64(
    ptrs: *const *mut HolographicPageGuard,
    data_flat: *const u64,
    num_pages: usize,
    words_per_page: usize,
) -> i32 {
    if ptrs.is_null() || data_flat.is_null() { return -1; }
    let p_slice = slice::from_raw_parts(ptrs, num_pages);
    let d_slice = slice::from_raw_parts(data_flat, num_pages * words_per_page);
    for i in 0..num_pages {
        if p_slice[i].is_null() { return -1; }
        let g = &mut *p_slice[i];
        if g.n_words != words_per_page { return -1; }
        let off = i * words_per_page;
        g.seal(&d_slice[off..off + words_per_page]);
    }
    0
}

/// Batched multi-page C-ABI verify & heal (one FFI transition for all L layers).
/// Returns total healed count (>= 0) on success, or negative error code if any page is unrecoverable.
/// `status_out` (optional, may be null) receives per-page status (0=clean, 1/2=healed, -1=unrecoverable).
#[no_mangle]
pub unsafe extern "C" fn rust_batch_page_guard_verify_heal_u64(
    ptrs: *const *mut HolographicPageGuard,
    data_flat: *mut u64,
    num_pages: usize,
    words_per_page: usize,
    status_out: *mut i32,
) -> i32 {
    if ptrs.is_null() || data_flat.is_null() { return -1; }
    let p_slice = slice::from_raw_parts(ptrs, num_pages);
    let d_slice = slice::from_raw_parts_mut(data_flat, num_pages * words_per_page);
    let mut total_healed: i32 = 0;
    let mut any_fail = false;
    for i in 0..num_pages {
        if p_slice[i].is_null() { return -1; }
        let g = &*p_slice[i];
        if g.n_words != words_per_page { return -1; }
        let off = i * words_per_page;
        let rc = g.verify_heal(&mut d_slice[off..off + words_per_page]);
        if !status_out.is_null() {
            *status_out.add(i) = rc;
        }
        if rc < 0 {
            any_fail = true;
        } else {
            total_healed += rc;
        }
    }
    if any_fail { -1 } else { total_healed }
}
