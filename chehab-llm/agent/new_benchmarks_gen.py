"""Generate VecLang baselines for new chehab benchmarks.

Currently emits:
  1. covariance_numerator
  2. single_conv_layer
  3. variance_numerator
  4. single_fc_layer_with_poly_relu  (square activation, CryptoNets-style)
  5. harris_response_map             (3x3 box-sum window over Sobel gradients)

VecLang grammar reminders (authoritative):
- (+ a b) and (* a b) are STRICTLY BINARY. Any n-ary form is invalid.
- (- a b) binary, (- a) unary.
- Identifiers match /[A-Za-z_][A-Za-z0-9_]*/.
- Integer literals are bare integers.
- Vec lanes must be scalar; no nested Vec* inside a Vec.
"""

from pathlib import Path
from typing import List, Optional


def fold_add(terms: List[str]) -> str:
    """Left-fold a list of scalar terms with binary +."""
    if not terms:
        return "0"
    expr = terms[0]
    for t in terms[1:]:
        expr = f"(+ {expr} {t})"
    return expr


# --------------------------------------------------------------------- #
# Benchmark 1: Covariance numerator
#
#   cov_num(x, y) = N * sum_i x_i*y_i  -  (sum_i x_i) * (sum_i y_i)
#
# BFV-honest: all integer ops; client divides by N^2 after decryption.
# Inputs: x_0..x_{N-1}, y_0..y_{N-1}.  Output: single scalar.
# --------------------------------------------------------------------- #

def covariance_expr(n: int) -> str:
    sxy = fold_add([f"(* x_{i} y_{i})" for i in range(n)])
    sx = fold_add([f"x_{i}" for i in range(n)])
    sy = fold_add([f"y_{i}" for i in range(n)])
    return f"(- (* {n} {sxy}) (* {sx} {sy}))"


# --------------------------------------------------------------------- #
# Benchmark 2: Single Conv Layer
#
# A multi-channel 2D convolution (the canonical CNN layer primitive),
# distinguishing it from chehab's existing single-filter image kernels
# (gx_kernel, gy_kernel, box_blur, roberts_cross are all 1->1 channel).
#
# Configuration:
#   - input feature maps: C_in = 2
#   - output feature maps: C_out = 1
#   - kernel: 3x3, integer weights (BFV-friendly)
#   - same padding (zeros outside the spatial extent)
#
# Inputs:  in_c_i_j   for c in {0,1},  i,j in [0, H)
# Output:  one (Vec ...) packing H*W lanes row-major.
#
# Integer kernels (per input channel):
#   K0 (Sobel-X-like, channel 0):
#       [[ 1,  0, -1],
#        [ 2,  0, -2],
#        [ 1,  0, -1]]
#   K1 (Laplacian-like, channel 1):
#       [[ 0, -1,  0],
#        [-1,  4, -1],
#        [ 0, -1,  0]]
# --------------------------------------------------------------------- #

K0 = [
    [1, 0, -1],
    [2, 0, -2],
    [1, 0, -1],
]
K1 = [
    [0, -1, 0],
    [-1, 4, -1],
    [0, -1, 0],
]
KERNELS = [K0, K1]


def fmt_signed(w: int, sym: str) -> str:
    """Return a scalar VecLang term for w * sym, w an integer literal.

    Drops the multiplication when w == 0 (returns None to skip),
    drops the multiplier when |w| == 1 (uses sym or unary negation).
    """
    if w == 0:
        return None
    if w == 1:
        return sym
    if w == -1:
        return f"(- {sym})"
    if w < 0:
        return f"(- (* {-w} {sym}))"
    return f"(* {w} {sym})"


def conv_lane(c_in: int, h: int, w: int, oi: int, oj: int) -> str:
    """Scalar VecLang expression for output lane (oi, oj).

    out[oi][oj] = sum_{c, u, v} K_c[u][v] * pad(in_c)[oi+u-1][oj+v-1]
    where pad fills zeros outside [0, h) x [0, w).
    """
    terms: List[str] = []
    for c in range(c_in):
        K = KERNELS[c]
        for u in range(3):
            for v in range(3):
                weight = K[u][v]
                if weight == 0:
                    continue
                ii = oi + u - 1
                jj = oj + v - 1
                if 0 <= ii < h and 0 <= jj < w:
                    sym = f"in_{c}_{ii}_{jj}"
                    term = fmt_signed(weight, sym)
                    if term is not None:
                        terms.append(term)
    if not terms:
        return "0"
    return fold_add(terms)


def conv_expr(side: int, c_in: int = 2) -> str:
    """Single conv layer over a side x side image with c_in input channels."""
    lanes = [conv_lane(c_in, side, side, oi, oj)
             for oi in range(side) for oj in range(side)]
    return "(Vec " + " ".join(lanes) + ")"


# --------------------------------------------------------------------- #
# Benchmark 3: Variance numerator
#
#   var_num(x) = N * sum_i x_i^2  -  (sum_i x_i)^2
#
# BFV-honest: integer-only; client divides by N^2 after decryption.
# Inputs:  x_0..x_(N-1)  (N scalar ciphertexts)
# Output:  1 scalar
# --------------------------------------------------------------------- #

def variance_expr(n: int) -> str:
    ssq = fold_add([f"(* x_{i} x_{i})" for i in range(n)])
    s = fold_add([f"x_{i}" for i in range(n)])
    return f"(- (* {n} {ssq}) (* {s} {s}))"


# --------------------------------------------------------------------- #
# Benchmark 4: Single FC layer + polynomial ReLU
#
#   y_m = activation( bias_m + sum_d W[m][d] * x_d )
#
# Activation is the CryptoNets-style "square" polynomial activation:
#       activation(z) = z^2
# This is the canonical degree-2 polynomial ReLU surrogate used in BFV
# encrypted-NN inference (Gilad-Bachrach et al., 2016).
#
# Configuration:
#   - input dimension D
#   - output dimension M (= D in this benchmark, so each variant scales both)
#   - integer weights / biases generated deterministically (small magnitudes)
#
# Inputs:  x_0..x_(D-1)  (D scalar ciphertexts)
# Output:  one (Vec ...) of M lanes (= D lanes)
# --------------------------------------------------------------------- #

def fc_weights(D: int, M: int):
    """Deterministic integer weight/bias matrix in {-2,-1,0,1,2}."""
    weights = [[((m * 3 + d * 7 + 11) % 5) - 2 for d in range(D)] for m in range(M)]
    biases = [((m * 5 + 1) % 3) - 1 for m in range(M)]
    return weights, biases


def fc_linear_term(D: int, m: int, weights, biases) -> str:
    """Scalar VecLang expression for bias_m + sum_d W[m][d] * x_d (no activation)."""
    terms: List[str] = []
    if biases[m] != 0:
        terms.append(str(biases[m]))
    for d in range(D):
        term = fmt_signed(weights[m][d], f"x_{d}")
        if term is not None:
            terms.append(term)
    return fold_add(terms) if terms else "0"


def fc_relu_lane(D: int, m: int, weights, biases) -> str:
    """One output lane: square of the linear pre-activation (CryptoNets-style)."""
    linear = fc_linear_term(D, m, weights, biases)
    # No CSE in VecLang; the linear sub-expression must literally be repeated.
    return f"(* {linear} {linear})"


def fc_relu_expr(D: int, M: Optional[int] = None) -> str:
    if M is None:
        M = D
    weights, biases = fc_weights(D, M)
    lanes = [fc_relu_lane(D, m, weights, biases) for m in range(M)]
    return "(Vec " + " ".join(lanes) + ")"


# --------------------------------------------------------------------- #
# Benchmark 5: Harris corner response map
#
# response[i][j] = det(M) - k * trace(M)^2
# with M the structure tensor over a 3x3 box window of Sobel gradients:
#   Sxx = sum_w Ix^2     Syy = sum_w Iy^2     Sxy = sum_w Ix*Iy
#   det(M)   = Sxx * Syy - Sxy^2
#   trace(M) = Sxx + Syy
# Using k = 1 (BFV-honest: keep response a clean integer; client thresholds).
#
# Sobel kernels (3x3, integer):
#   Sx = [[-1, 0, 1],[-2, 0, 2],[-1, 0, 1]]
#   Sy = [[-1,-2,-1],[ 0, 0, 0],[ 1, 2, 1]]
#
# Same-padding everywhere (zeros outside [0, side)).  Output Vec packs
# side*side lanes row-major so the slot_count is side^2.
# --------------------------------------------------------------------- #

SOBEL_X = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
SOBEL_Y = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]


def sobel_at(side: int, i: int, j: int, kernel) -> str:
    """3x3 Sobel response at pixel (i, j); zero pad outside [0, side)."""
    terms: List[str] = []
    for u in range(3):
        for v in range(3):
            w = kernel[u][v]
            if w == 0:
                continue
            ii = i + u - 1
            jj = j + v - 1
            if 0 <= ii < side and 0 <= jj < side:
                term = fmt_signed(w, f"in_{ii}_{jj}")
                if term is not None:
                    terms.append(term)
    return fold_add(terms) if terms else "0"


def harris_lane(side: int, oi: int, oj: int, win: int = 3) -> str:
    """response = Sxx*Syy - Sxy^2 - (Sxx + Syy)^2  (with k = 1)."""
    half = win // 2
    ixx_terms: List[str] = []
    iyy_terms: List[str] = []
    ixy_terms: List[str] = []
    for u in range(win):
        for v in range(win):
            ii = oi + u - half
            jj = oj + v - half
            if not (0 <= ii < side and 0 <= jj < side):
                continue
            ix = sobel_at(side, ii, jj, SOBEL_X)
            iy = sobel_at(side, ii, jj, SOBEL_Y)
            if ix != "0":
                ixx_terms.append(f"(* {ix} {ix})")
            if iy != "0":
                iyy_terms.append(f"(* {iy} {iy})")
            if ix != "0" and iy != "0":
                ixy_terms.append(f"(* {ix} {iy})")

    Sxx = fold_add(ixx_terms) if ixx_terms else "0"
    Syy = fold_add(iyy_terms) if iyy_terms else "0"
    Sxy = fold_add(ixy_terms) if ixy_terms else "0"
    det = f"(- (* {Sxx} {Syy}) (* {Sxy} {Sxy}))"
    trace = f"(+ {Sxx} {Syy})"
    return f"(- {det} (* {trace} {trace}))"


def harris_expr(side: int) -> str:
    lanes = [harris_lane(side, oi, oj) for oi in range(side) for oj in range(side)]
    return "(Vec " + " ".join(lanes) + ")"


# --------------------------------------------------------------------- #
# Emit
# --------------------------------------------------------------------- #

def is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


SLOT_MIN, SLOT_MAX = 1, 65536  # CompilerConfig.slot_count range; powers of 2 only.


def main() -> None:
    out = []
    out.append("# New chehab benchmarks (VecLang, BFV-honest)")
    out.append("#")
    out.append("# Each expression is a single VecLang S-expression, suitable as the")
    out.append("# baseline input to chehab's optimizer (egraph / RL).  No `let`, no CSE,")
    out.append("# no n-ary +/*; every form mirrors veclang_grammar.md.")
    out.append("")
    out.append("# Validity of chosen input_slots")
    out.append("# ------------------------------")
    out.append("# chehab.compile_benchmark accepts slot_count in {1, 2, 4, 8, 16, ...}")
    out.append("# (powers of 2) within [1, 65536].  Sources:")
    out.append("#   - prompts/config_proposer_system.md:25")
    out.append("#   - chehab_agent/models.py:50  (Field(default=4, ge=1, le=65536))")
    out.append("# Every input_slots value below is verified pow-of-2 and in range.")
    out.append("#")
    out.append("# Benchmark               | input_slots | #inputs | #outputs | natural slot_count | valid")
    out.append("# ------------------------+-------------+---------+----------+--------------------+------")
    for N in (4, 8, 16, 32, 64):
        ok = is_pow2(N) and SLOT_MIN <= N <= SLOT_MAX
        out.append(f"# covariance_numerator         | N = {N:<7} | {2*N:>7} | {1:>8} | {N:>18} | {'YES' if ok else 'NO ':<3}")
    for side in (4, 8, 16):
        sl = side * side
        ok = is_pow2(side) and is_pow2(sl) and SLOT_MIN <= sl <= SLOT_MAX
        out.append(f"# single_conv_layer            | side = {side:<4} | {2*sl:>7} | {sl:>8} | {sl:>18} | {'YES' if ok else 'NO ':<3}")
    for N in (4, 8, 16, 32, 64):
        ok = is_pow2(N) and SLOT_MIN <= N <= SLOT_MAX
        out.append(f"# variance_numerator           | N = {N:<7} | {N:>7} | {1:>8} | {N:>18} | {'YES' if ok else 'NO ':<3}")
    for D in (4, 8, 16, 32):
        ok = is_pow2(D) and SLOT_MIN <= D <= SLOT_MAX
        out.append(f"# fc_layer_with_poly_relu      | D = {D:<7} | {D:>7} | {D:>8} | {D:>18} | {'YES' if ok else 'NO ':<3}")
    for side in (4, 8):
        sl = side * side
        ok = is_pow2(side) and is_pow2(sl) and SLOT_MIN <= sl <= SLOT_MAX
        out.append(f"# harris_response_map          | side = {side:<4} | {sl:>7} | {sl:>8} | {sl:>18} | {'YES' if ok else 'NO ':<3}")
    out.append("")

    # ---- Benchmark 1: Covariance ----
    out.append("=" * 72)
    out.append("BENCHMARK 1: covariance_numerator")
    out.append("=" * 72)
    out.append("Computation: N * sum_i (x_i * y_i)  -  (sum_i x_i) * (sum_i y_i)")
    out.append("Domain:      statistics / analytics  (NEW domain for chehab)")
    out.append("BFV note:    integer-only; client divides by N^2 after decryption.")
    out.append("Inputs:      x_0..x_(N-1), y_0..y_(N-1)   (2N scalar ciphertexts)")
    out.append("Output:      1 scalar")
    out.append("")
    for n in (4, 8, 16, 32, 64):
        out.append(f"--- input_slots = {n}  (N = {n}, 2N inputs, 1 output) ---")
        out.append(covariance_expr(n))
        out.append("")

    # ---- Benchmark 2: Single Conv Layer ----
    out.append("=" * 72)
    out.append("BENCHMARK 2: single_conv_layer")
    out.append("=" * 72)
    out.append("Computation: 2D convolution, C_in=2, C_out=1, K=3, same padding (zero).")
    out.append("             out[i][j] = sum_{c,u,v} K_c[u][v] * pad(in_c)[i+u-1][j+v-1]")
    out.append("Domain:      ML inference primitives  (NEW domain for chehab)")
    out.append("BFV note:    integer kernel weights as literals; pure integer arithmetic.")
    out.append("             Distinct from gx_kernel / box_blur (which are 1->1 channel,")
    out.append("             single filter) because this composes 2 input channels.")
    out.append("Kernels:     K0 = [[ 1, 0,-1],[ 2, 0,-2],[ 1, 0,-1]]  (Sobel-X-like)")
    out.append("             K1 = [[ 0,-1, 0],[-1, 4,-1],[ 0,-1, 0]]  (Laplacian-like)")
    out.append("Inputs:      in_c_i_j  for c in {0,1}, i,j in [0, side)   (2 * side^2)")
    out.append("Output:      Vec packing side*side lanes (row-major).")
    out.append("")
    for side in (4, 8, 16):
        n_inputs = 2 * side * side
        n_outputs = side * side
        out.append(
            f"--- input_slots = {side}x{side}  ({n_inputs} inputs, {n_outputs} outputs) ---"
        )
        out.append(conv_expr(side, c_in=2))
        out.append("")

    # ---- Benchmark 3: Variance numerator ----
    out.append("=" * 72)
    out.append("BENCHMARK 3: variance_numerator")
    out.append("=" * 72)
    out.append("Computation: N * sum_i x_i^2  -  (sum_i x_i)^2")
    out.append("Domain:      statistics / analytics  (NEW domain for chehab)")
    out.append("BFV note:    integer-only; client divides by N^2 after decryption.")
    out.append("Inputs:      x_0..x_(N-1)   (N scalar ciphertexts)")
    out.append("Output:      1 scalar")
    out.append("")
    for n in (4, 8, 16, 32, 64):
        out.append(f"--- input_slots = {n}  (N = {n}, N inputs, 1 output) ---")
        out.append(variance_expr(n))
        out.append("")

    # ---- Benchmark 4: Single FC layer + polynomial ReLU ----
    out.append("=" * 72)
    out.append("BENCHMARK 4: single_fc_layer_with_poly_relu")
    out.append("=" * 72)
    out.append("Computation: y_m = ( bias_m + sum_d W[m][d] * x_d )^2")
    out.append("             square activation = CryptoNets-style polynomial ReLU.")
    out.append("Domain:      ML inference primitives  (extends conv_layer cluster)")
    out.append("BFV note:    integer weights/biases as literals; pure integer arithmetic.")
    out.append("             The square activation duplicates the linear pre-activation")
    out.append("             expression because VecLang has no `let`/CSE.")
    out.append("Weights:     W[m][d] = ((3m + 7d + 11) mod 5) - 2  in {-2,-1,0,1,2}")
    out.append("Biases:      b[m]    = ((5m + 1) mod 3) - 1        in {-1, 0, 1}")
    out.append("Inputs:      x_0..x_(D-1)   (D scalar ciphertexts)")
    out.append("Output:      Vec packing M = D output lanes (square FC).")
    out.append("")
    for D in (4, 8, 16, 32):
        out.append(f"--- input_slots = {D}  (D = M = {D}, {D} inputs, {D} outputs) ---")
        out.append(fc_relu_expr(D, M=D))
        out.append("")

    # ---- Benchmark 5: Harris corner response map ----
    out.append("=" * 72)
    out.append("BENCHMARK 5: harris_response_map")
    out.append("=" * 72)
    out.append("Computation: response[i][j] = det(M) - trace(M)^2  with k = 1.")
    out.append("             M = sum_w [[Ix^2, Ix*Iy], [Ix*Iy, Iy^2]]  over a 3x3 box")
    out.append("             window of Sobel-X/-Y gradients.")
    out.append("             det(M) = Sxx*Syy - Sxy^2,  trace(M) = Sxx + Syy")
    out.append("             response = Sxx*Syy - Sxy^2 - (Sxx + Syy)^2")
    out.append("Domain:      computer-vision pipeline (NEW for chehab: composes Sobel +")
    out.append("             windowed accumulation + polynomial response, depth ~6+).")
    out.append("BFV note:    pure integer; client thresholds the response after decrypt.")
    out.append("             All intermediates duplicated explicitly (no CSE in VecLang).")
    out.append("Sobel:       Sx = [[-1, 0, 1],[-2, 0, 2],[-1, 0, 1]]")
    out.append("             Sy = [[-1,-2,-1],[ 0, 0, 0],[ 1, 2, 1]]")
    out.append("Inputs:      in_i_j  for i,j in [0, side)   (side^2 pixels)")
    out.append("Output:      Vec packing side*side lanes (row-major), same-padding.")
    out.append("")
    for side in (4, 8):
        sl = side * side
        out.append(
            f"--- input_slots = {side}x{side}  ({sl} inputs, {sl} outputs) ---"
        )
        out.append(harris_expr(side))
        out.append("")

    text = "\n".join(out) + "\n"

    target = Path(__file__).resolve().parent / "new_benchmarks.txt"
    target.write_text(text, encoding="utf-8")
    print(f"wrote {target}")
    print(f"file size: {len(text)} bytes")


if __name__ == "__main__":
    main()
