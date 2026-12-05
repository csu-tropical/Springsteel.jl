# ============================================================================
# Banded LLᵀ Cholesky factorization for cubic B-spline (P+Q) systems
# ============================================================================
#
# The Ooyama (2002) variational matrix `(P + Q)` for cubic B-splines has fixed
# half-bandwidth 3 (7-point stencil) by construction. After folding the
# boundary conditions through the projection matrix Γ, the resulting open-form
# matrix `Γ(P+Q)Γᵀ` retains bandwidth 3 for all non-periodic boundary types
# (R0, R1Tx, R2T*x, R3, R3X). The PERIODIC case is the only exception: the
# wraparound rows in Γ couple the corner blocks and break the strict band
# structure. We handle that case via a dense Cholesky fallback.
#
# This module provides:
#
#   AbstractSplineFactor      — abstract supertype dispatched by SAtransform!
#   BandedCholesky3           — banded LLᵀ factor in (4 × n) lower-band storage
#   DenseSplineFactor         — wrapper around LinearAlgebra.Cholesky for the
#                               periodic-BC case
#   cholesky_banded3(A)       — constructor; asserts bandwidth ≤ 3
#   cholesky_dense_factor(A)  — periodic fallback constructor
#   LinearAlgebra.ldiv!(out, F, b) — allocation-free solve for both factor types
#
# The bandwidth is hard-coded to 3 because cubic B-splines have a 7-point
# stencil. Higher-order splines would be a separate basis type.

using LinearAlgebra: Symmetric, Cholesky, cholesky, mul!, ldiv!

# ── Type hierarchy ──────────────────────────────────────────────────────────

"""
    AbstractSplineFactor

Abstract supertype for the factorization stored in [`Spline1D`](@ref) for the
variational `(P+Q)` and `(P¹+Q)` systems. Concrete subtypes:

- [`BandedCholesky3`](@ref) — banded LLᵀ Cholesky for the common (non-periodic)
  case; allocation-free `ldiv!`, ~6.4 KB storage at n=200.
- [`DenseSplineFactor`](@ref) — dense LLᵀ Cholesky for the periodic-BC case
  where the banded structure is broken by corner wraparound.

Both expose the same `LinearAlgebra.ldiv!(out, F, b)` API used by
[`SAtransform!`](@ref) and the integration path.
"""
abstract type AbstractSplineFactor end

"""
    BandedCholesky3 <: AbstractSplineFactor

Banded LLᵀ Cholesky factor for symmetric positive-definite matrices with
half-bandwidth ≤ 3 (cubic B-spline (P+Q) systems).

The factor is stored in **lower-band storage** of shape `(4, n)`:
```
L_band[1, j] = L[j, j]                      (diagonal)
L_band[2, j] = L[j+1, j]                    (1st sub-diagonal)
L_band[3, j] = L[j+2, j]                    (2nd sub-diagonal)
L_band[4, j] = L[j+3, j]                    (3rd sub-diagonal)
```
where `L` satisfies `A = L Lᵀ`.

Construct with [`cholesky_banded3`](@ref). Solve with
`LinearAlgebra.ldiv!(out, F, b)`, which is allocation-free.
"""
struct BandedCholesky3 <: AbstractSplineFactor
    L::Matrix{Float64}   # (4, n) lower-band storage; overwritten in place by the factor
    n::Int
end

"""
    DenseSplineFactor <: AbstractSplineFactor

Dense LLᵀ Cholesky fallback for the periodic-BC case, where Γ wraparound
breaks the banded structure of `Γ(P+Q)Γᵀ`. Wraps a standard
`LinearAlgebra.Cholesky{Float64, Matrix{Float64}}`.

The dense path is allocation-free in `ldiv!` (LAPACK `potrs` writes the
solve in place) and matrices are small in practice; periodic boundary
conditions are an edge case in Springsteel since Fourier basis is preferred
for periodic geometries.
"""
struct DenseSplineFactor <: AbstractSplineFactor
    F::Cholesky{Float64, Matrix{Float64}}
end

"""
    PointConstrainedFactor <: AbstractSplineFactor

Solver of the open-form system `Γ(P+Q)Γᵀ c = g` restricted to the coefficients whose spline
VANISHES at a set of leading mish points (`SplineParameters.zero_mish_left`). It is the
minimiser of the ordinary fit over that subspace, a linear map `g → c`, so it slots into
`SAtransform!` (and every other caller of `ldiv!(out, F, g)`) in place of the banded factor.

The point constraints touch only the first `h0` interior coefficients (the "head"). Their null
space is parametrised as `c[1:z] = 0`, `c[z+1:h0] = Zw * y` (`d ≤ 3` columns, see
`_point_constrained_factor`), and the remaining "tail" `c[h0+1:n]` is free. In the ordering
(tail reversed, y) the reduced matrix is banded except for a `d × 3` coupling and a `d × d`
dense head block, so its Cholesky factor is the leading `n - h0` columns of the banded factor
`Lrev` of the REVERSED full matrix (shared by every constrained spline of one parameter set:
a leading principal block's factor is the leading block of the factor) plus `L21` and `L22`.
Storage per constrained spline: `(h0 - z) × d + 3d + d²` numbers.
"""
struct PointConstrainedFactor <: AbstractSplineFactor
    n::Int                    # interior (open-form) dimension
    z::Int                    # leading interior coefficients held at exactly zero
    h0::Int                   # head = 1:h0; window = z+1:h0; tail = h0+1:n
    d::Int                    # null-space dimension of the head (0 ≤ d ≤ 3)
    Zw::Matrix{Float64}       # (h0 - z) × d, orthonormal columns
    Lrev::BandedCholesky3     # banded factor of the reversed full open-form matrix (shared)
    L21::Matrix{Float64}      # d × mq coupling, column q ↔ tail coefficient h0 + mq + 1 - q
    L22::Matrix{Float64}      # d × d lower Cholesky factor of the head's Schur complement
end

# ── Constructors ────────────────────────────────────────────────────────────

"""
    cholesky_banded3(A::Symmetric{Float64, Matrix{Float64}}) -> BandedCholesky3

Compute the banded LLᵀ Cholesky factorization of a symmetric positive-definite
matrix with half-bandwidth ≤ 3.

Asserts that all entries `A[i, j]` with `|i - j| > 3` are zero. If your
matrix violates this (e.g. periodic BC corner couplings), use
[`cholesky_dense_factor`](@ref) instead.

Throws `PosDefException` if the matrix is not positive definite.
"""
function cholesky_banded3(A::Symmetric{Float64, Matrix{Float64}})
    n = size(A, 1)
    _assert_bandwidth_3(A)
    L = zeros(Float64, 4, n)
    # Copy lower triangle (within band) into band storage.
    @inbounds for j in 1:n
        ihi = min(n, j + 3)
        for i in j:ihi
            L[1 + i - j, j] = A[i, j]
        end
    end
    _band_factor3!(L, n)
    return BandedCholesky3(L, n)
end

"""
    cholesky_dense_factor(A::Symmetric{Float64, Matrix{Float64}}) -> DenseSplineFactor

Compute a dense LLᵀ Cholesky factorization wrapped as a `DenseSplineFactor`.
Used as the periodic-BC fallback for `Spline1D`.
"""
function cholesky_dense_factor(A::Symmetric{Float64, Matrix{Float64}})
    return DenseSplineFactor(cholesky(A))
end

# ── Bandwidth assertion (insurance against future BC additions) ─────────────

"""
    _assert_bandwidth_3(A) -> Nothing

Verify that all entries of `A` outside the half-bandwidth-3 band are exactly
zero. The cubic B-spline `(P+Q)` matrix has this structure by construction;
the assertion catches any future regression in `calcGammaBC` or
`calcPQfactor` that would silently violate the banded assumption.
"""
function _assert_bandwidth_3(A::Symmetric{Float64, Matrix{Float64}})
    n = size(A, 1)
    @inbounds for j in 1:n
        for i in (j + 4):n
            if A[i, j] != 0.0
                throw(ArgumentError(
                    "cholesky_banded3 expects half-bandwidth ≤ 3, but A[$i, $j] = " *
                    "$(A[i, j]) is outside the band. Use cholesky_dense_factor for " *
                    "periodic BCs or matrices with broader structure."))
            end
        end
    end
    return nothing
end

# ── Banded factor (in-place over lower-band storage) ────────────────────────

# A = L Lᵀ where L has the same lower bandwidth (3) as A.
#
# For j = 1..n:
#   L[j,j] = sqrt(A[j,j] - Σ_{k=max(1,j-3):j-1} L[j,k]²)
#   For i = j+1..min(n, j+3):
#     L[i,j] = (A[i,j] - Σ_{k=max(1,j-3):j-1} L[i,k] · L[j,k]) / L[j,j]
#
# In band storage (lower):
#   L[j,k] for k<j  is L[1 + j - k, k]
#   L[i,k] for k<j  is L[1 + i - k, k]
#   L[j,j]          is L[1, j]
#   L[i,j] for i>j  is L[1 + i - j, j]
#
# All inner-loop accesses are within the (4, n) band storage, so the
# inner sum is at most 3 multiply-adds.
function _band_factor3!(L::Matrix{Float64}, n::Int)
    @inbounds for j in 1:n
        # Diagonal: L[j,j] = sqrt(A[j,j] - Σ L[j,k]² for k in (j-3..j-1))
        d = L[1, j]
        kstart_diag = max(1, j - 3)
        for k in kstart_diag:(j - 1)
            ljk = L[1 + j - k, k]
            d -= ljk * ljk
        end
        if d <= 0.0
            throw(LinearAlgebra.PosDefException(j))
        end
        ljj = sqrt(d)
        L[1, j] = ljj
        inv_ljj = 1.0 / ljj

        # Sub-diagonal entries L[i,j] for i = j+1 .. min(n, j+3).
        # The inner sum runs over k where both L[i,k] and L[j,k] are in-band,
        # i.e. k ≥ max(i-3, j-3) = i-3 (since i > j). The range i-3..j-1 has
        # j-1-(i-3)+1 = j-i+3 terms — 2 for i=j+1, 1 for i=j+2, 0 for i=j+3.
        ihi = min(n, j + 3)
        for i in (j + 1):ihi
            s = L[1 + i - j, j]
            kstart = max(1, i - 3)
            for k in kstart:(j - 1)
                s -= L[1 + i - k, k] * L[1 + j - k, k]
            end
            L[1 + i - j, j] = s * inv_ljj
        end
    end
    return L
end

# ── Forward / backward banded triangular solves ─────────────────────────────

# Forward solve: L y = b   (writes y in place, reading b separately)
function _band_forward_solve3!(y::AbstractVector{Float64},
                                L::Matrix{Float64},
                                n::Int,
                                b::AbstractVector{Float64})
    @inbounds for i in 1:n
        s = b[i]
        kstart = max(1, i - 3)
        for k in kstart:(i - 1)
            s -= L[1 + i - k, k] * y[k]
        end
        y[i] = s / L[1, i]
    end
    return y
end

# Backward solve: Lᵀ x = y   (writes x in place; safe to alias x === y)
function _band_backward_solve3!(x::AbstractVector{Float64},
                                 L::Matrix{Float64},
                                 n::Int,
                                 y::AbstractVector{Float64})
    @inbounds for i in n:-1:1
        s = y[i]
        khi = min(n, i + 3)
        for k in (i + 1):khi
            s -= L[1 + k - i, i] * x[k]
        end
        x[i] = s / L[1, i]
    end
    return x
end

# ── ldiv! dispatch ──────────────────────────────────────────────────────────

"""
    LinearAlgebra.ldiv!(out, F::BandedCholesky3, b) -> out

Solve `A x = b` where `A = L Lᵀ` is the factorization stored in `F`. Writes
the result into `out`. Allocation-free; `out` and `b` may not alias.
"""
function LinearAlgebra.ldiv!(out::AbstractVector{Float64},
                              F::BandedCholesky3,
                              b::AbstractVector{Float64})
    _band_forward_solve3!(out, F.L, F.n, b)
    _band_backward_solve3!(out, F.L, F.n, out)
    return out
end

"""
    LinearAlgebra.ldiv!(out, F::DenseSplineFactor, b) -> out

Periodic-BC fallback solve via dense LAPACK Cholesky. Allocation-free.
"""
function LinearAlgebra.ldiv!(out::AbstractVector{Float64},
                              F::DenseSplineFactor,
                              b::AbstractVector{Float64})
    copyto!(out, b)
    ldiv!(F.F, out)
    return out
end

"""
    LinearAlgebra.ldiv!(out, F::PointConstrainedFactor, g) -> out

Constrained solve (see `PointConstrainedFactor`). Allocation-free and free of shared
mutable state (the factor is shared through the spline-template cache): the tail is solved in
place in `out[h0+1:n]` through the reversed index map, and the `d ≤ 3` head unknowns live in
locals. `out` and `g` may not alias.
"""
function LinearAlgebra.ldiv!(out::AbstractVector{Float64},
                              F::PointConstrainedFactor,
                              g::AbstractVector{Float64})
    n, z, h0, d = F.n, F.z, F.h0, F.d
    m  = n - h0
    L  = F.Lrev.L
    Zw = F.Zw; L21 = F.L21; L22 = F.L22
    mq = size(L21, 2)
    nw = h0 - z
    # 1. forward solve on the tail, reversed: rev index i ↔ coefficient n + 1 - i
    @inbounds for i in 1:m
        s = g[n + 1 - i]
        for k in max(1, i - 3):(i - 1)
            s -= L[1 + i - k, k] * out[n + 1 - k]
        end
        out[n + 1 - i] = s / L[1, i]
    end
    # 2. head: r = Zwᵀ g[window] − L21 u_tail, then L22 L22ᵀ y = r
    y1 = 0.0; y2 = 0.0; y3 = 0.0
    @inbounds if d > 0
        r1 = 0.0; r2 = 0.0; r3 = 0.0
        for p in 1:nw
            gp = g[z + p]
            r1 += Zw[p, 1] * gp
            d > 1 && (r2 += Zw[p, 2] * gp)
            d > 2 && (r3 += Zw[p, 3] * gp)
        end
        for q in 1:mq
            uq = out[h0 + mq + 1 - q]
            r1 -= L21[1, q] * uq
            d > 1 && (r2 -= L21[2, q] * uq)
            d > 2 && (r3 -= L21[3, q] * uq)
        end
        u1 = r1 / L22[1, 1]
        u2 = d > 1 ? (r2 - L22[2, 1] * u1) / L22[2, 2] : 0.0
        u3 = d > 2 ? (r3 - L22[3, 1] * u1 - L22[3, 2] * u2) / L22[3, 3] : 0.0
        y3 = d > 2 ? u3 / L22[3, 3] : 0.0
        y2 = d > 1 ? (u2 - (d > 2 ? L22[3, 2] * y3 : 0.0)) / L22[2, 2] : 0.0
        y1 = (u1 - (d > 1 ? L22[2, 1] * y2 : 0.0) - (d > 2 ? L22[3, 1] * y3 : 0.0)) / L22[1, 1]
        # 3. tail right-hand side of the backward solve: u_tail − L21ᵀ y
        for q in 1:mq
            t = L21[1, q] * y1
            d > 1 && (t += L21[2, q] * y2)
            d > 2 && (t += L21[3, q] * y3)
            out[h0 + mq + 1 - q] -= t
        end
    end
    # 4. backward solve on the tail, reversed
    @inbounds for i in m:-1:1
        s = out[n + 1 - i]
        for k in (i + 1):min(m, i + 3)
            s -= L[1 + k - i, i] * out[n + 1 - k]
        end
        out[n + 1 - i] = s / L[1, i]
    end
    # 5. head coefficients: zeros, then the window Zw y
    @inbounds for i in 1:z
        out[i] = 0.0
    end
    @inbounds for p in 1:nw
        t = 0.0
        d > 0 && (t += Zw[p, 1] * y1)
        d > 1 && (t += Zw[p, 2] * y2)
        d > 2 && (t += Zw[p, 3] * y3)
        out[z + p] = t
    end
    return out
end

# ── Backward-compat `\` operator ────────────────────────────────────────────
# The lower-level SAtransform / SIIntcoefficients APIs that take a factor
# positionally use `factor \ b`. Provide an allocating fallback that delegates
# to the in-place ldiv! method so those callers still work.

"""
    F \\ b -> Vector{Float64}

Allocating solve `A x = b` for `F::AbstractSplineFactor`. Provided for the
lower-level `SAtransform(sp, gammaBC, pqFactor, b)` /
`SIIntcoefficients(sp, gammaBC, p1Factor, uMish)` APIs that pass a factor
positionally. Hot-path callers should use the in-place
`LinearAlgebra.ldiv!(out, F, b)` form instead.
"""
function Base.:\(F::AbstractSplineFactor, b::AbstractVector{Float64})
    out = similar(b)
    return ldiv!(out, F, b)
end
