"""
cvqfl.py -- Continuous-variable Quantum Fourier Layer (CV-QFL), NumPy Gaussian simulator.

Conventions (hbar = 2, vacuum covariance = I, as in Strawberry Fields):
  quadrature order  r = (x_0..x_{n-1}, p_0..p_{n-1});  a -> U a  <=>  r -> S_U r,
  S_U = [[Re U, -Im U],[Im U, Re U]].
Two registers r1 (modes 0..N-1) and r2 (modes N..2N-1) hold an N x N image.
"""
import numpy as np
from skimage.metrics import structural_similarity as _ssim

# ----------------------------------------------------------------------------- DFT / CT
def bitrev(N):
    L = int(np.log2(N)); idx = np.arange(N); rev = np.zeros(N, int)
    for b in range(L):
        rev |= ((idx >> b) & 1) << (L - 1 - b)
    return rev

def perm_matrix(N):
    return np.eye(N)[bitrev(N)]            # (P x)_i = x[rev(i)]

def dft_matrix(N):
    return np.fft.fft(np.eye(N), axis=0, norm="ortho")   # unitary, e^{-2 pi i jk/N}/sqrt(N)

def ct_gates(N):
    """Butterfly list (stage, i, j, phi_k); each = R(phi_k+pi) on j, then BS(pi/4,0) on (i,j)."""
    L = int(np.log2(N)); g = []
    for s in range(1, L + 1):
        n = 2 ** s
        for blk in range(0, N, n):
            for k in range(n // 2):
                g.append((s, blk + k, blk + k + n // 2, -2 * np.pi * k / n))
    return g

def unitary_from_gates(N, gates, dphi=None, dth=None, inverse=False):
    """Amplitude unitary of the CT circuit (or of its physical inverse circuit) with optional
    static errors dphi (phase-gate angle error) and dth (beam-splitter angle error) per gate."""
    U = np.eye(N, dtype=complex)
    order = range(len(gates) - 1, -1, -1) if inverse else range(len(gates))
    for g in order:
        _, i, j, phi = gates[g]
        ph = phi + np.pi + (0 if dphi is None else dphi[g])
        th = np.pi / 4 + (0 if dth is None else dth[g])
        if inverse: ph, th = -ph, -th
        c, s = np.cos(th), np.sin(th)
        if not inverse:                                   # R then BS
            U[j, :] *= np.exp(1j * ph)
            ri, rj = U[i, :].copy(), U[j, :].copy()
            U[i, :] = c * ri - s * rj; U[j, :] = s * ri + c * rj
        else:                                             # BS^-1 then R^-1
            ri, rj = U[i, :].copy(), U[j, :].copy()
            U[i, :] = c * ri - s * rj; U[j, :] = s * ri + c * rj
            U[j, :] *= np.exp(1j * ph)
    return U

def S_from_U(U):
    return np.block([[U.real, -U.imag], [U.imag, U.real]])

def blockdiag2(A, B):
    n, m = A.shape[0], B.shape[0]
    Z = np.zeros((n + m, n + m), dtype=A.dtype); Z[:n, :n] = A; Z[n:, n:] = B
    return Z

# ----------------------------------------------------------------------------- local gate updates on covariance
def _apply_local(cov, idx, S):
    cov[idx, :] = S @ cov[idx, :]
    cov[:, idx] = cov[:, idx] @ S.T

def gates_on_cov(cov, gates, offset, ntot, inverse=False):
    """Apply the CT circuit (or its inverse) gate by gate on modes offset..offset+N-1 (O(ntot) per gate)."""
    order = range(len(gates) - 1, -1, -1) if inverse else range(len(gates))
    for g in order:
        _, i, j, phi = gates[g]
        ph = phi + np.pi; th = np.pi / 4
        if inverse: ph, th = -ph, -th
        xi, xj = offset + i, offset + j
        pi_, pj = ntot + xi, ntot + xj
        cr, sr = np.cos(ph), np.sin(ph)
        Rm = np.array([[cr, -sr], [sr, cr]])
        cb, sb = np.cos(th), np.sin(th)
        B = np.array([[cb, -sb], [sb, cb]])
        BS = np.block([[B, np.zeros((2, 2))], [np.zeros((2, 2)), B]])      # on (xi,xj,pi,pj)... see idx order
        idxB = [xi, xj, pi_, pj]
        Bfull = np.zeros((4, 4)); Bfull[np.ix_([0, 1], [0, 1])] = B; Bfull[np.ix_([2, 3], [2, 3])] = B
        if not inverse:
            _apply_local(cov, [xj, pj], Rm); _apply_local(cov, idxB, Bfull)
        else:
            _apply_local(cov, idxB, Bfull); _apply_local(cov, [xj, pj], Rm)
    return cov

# ----------------------------------------------------------------------------- bipartite Gaussian encoding
def encode_cov(D, lam, use_bitrev=True):
    """Return covariance (4N x 4N) with cross-block xx = lam * P D P^T (Eqs. 4-8 of Marcandelli et al.)."""
    N = D.shape[0]
    P = perm_matrix(N) if use_bitrev else np.eye(N)
    Din = P @ D @ P.T
    U, s, Vt = np.linalg.svd(lam * Din)
    r = 0.5 * np.arcsinh(s)
    ch, sh = np.cosh(2 * r), np.sinh(2 * r)
    n2 = 2 * N
    cov = np.zeros((4 * N, 4 * N))
    I = np.arange(N)
    cov[I, I] = ch; cov[N + I, N + I] = ch                          # xx local
    cov[n2 + I, n2 + I] = ch; cov[n2 + N + I, n2 + N + I] = ch      # pp local
    cov[I, N + I] = sh; cov[N + I, I] = sh                          # x1 x2
    cov[n2 + I, n2 + N + I] = -sh; cov[n2 + N + I, n2 + I] = -sh    # p1 p2
    Sint = blockdiag2(blockdiag2(U, Vt.T), blockdiag2(U, Vt.T))
    # blockdiag2 pairs (x1,x2) and (p1,p2): need x-block = diag(U,V), p-block = diag(U,V)
    cov = Sint @ cov @ Sint.T
    return cov, r

def dense_qft(N, inverse=False, Uf=None):
    """Dense symplectic of the CT QFT on both registers (4N x 4N)."""
    U = unitary_from_gates(N, ct_gates(N), inverse=inverse) if Uf is None else Uf
    W = blockdiag2(U, U)
    return S_from_U(W)

def loss_channel(cov, T):
    """Independent pure-loss channel, T per mode (len 2N): sigma -> X sigma X + (I - X^2)."""
    Xv = np.sqrt(np.r_[T, T]); c = Xv[:, None] * cov * Xv[None, :]
    c[np.diag_indices_from(c)] += 1 - Xv ** 2
    return c

def read_Z(cov, N):
    n2 = 2 * N
    return cov[:N, N:n2] + 1j * cov[:N, n2 + N: n2 + 2 * N]   # xx + i x(r1)p(r2)

def decode(cov, lam, N):
    P = perm_matrix(N)
    return P.T @ cov[:N, N:2 * N] @ P / lam

# ----------------------------------------------------------------------------- filter passes
def kabs(N):
    return np.abs(np.fft.fftfreq(N, 1.0 / N)).astype(int)

def disk_widths(R):
    """Column half-width w(t)=floor(sqrt(R^2-t^2)) of the disk |k|<=R on the row with |k_row|=t."""
    return np.array([int(np.floor(np.sqrt(R * R - t * t))) for t in range(R + 1)])

def lp_bands(N, R, p=None):
    """Separable binary passes whose union covers the disk |k|<=R.
    Rows are grouped by identical column support; groups are split into p contiguous bands and each band
    uses the widest support among its rows (outer cover).  p=1 -> circumscribed square (paper's mask),
    p=None -> exact disk with p = rank(M) = #distinct supports (provably minimal)."""
    ka = kabs(N); w = disk_widths(R)
    uniq = sorted(set(w.tolist()), reverse=True)            # distinct supports, widest first
    groups = [[t for t in range(R + 1) if w[t] == u] for u in uniq]
    p = len(groups) if p is None else p
    passes = []
    for chunk in np.array_split(np.arange(len(groups)), p):
        ts = [t for g in chunk for t in groups[g]]
        rows = np.isin(ka, ts).astype(float)
        cols = (ka <= w[min(ts)]).astype(float)
        passes.append((rows, cols))
    return passes

def hp_from_lp(N, R, lp):
    """Exact complement of the union of lp passes, again as non-overlapping separable binary passes."""
    ka = kabs(N); passes = []
    for rows, cols in lp:
        passes.append((rows, 1.0 - cols))
    passes.append(((ka > R).astype(float), np.ones(N)))
    return passes

def hp_corners(N, R):
    ka = kabs(N); return [((ka > R).astype(float), (ka > R).astype(float))]

def mask_from_passes(passes):
    return sum(np.outer(r, c) for r, c in passes)

def circular_mask(N, R, kind="lp"):
    ka = kabs(N); K = np.hypot(ka[:, None], ka[None, :])
    m = (K <= R).astype(float)
    return m if kind == "lp" else 1 - m

def classical_filter(D, M):
    """Classical unitary-FFT filter: IFFT2( M * FFT2(D) )."""
    return np.fft.ifft2(M * np.fft.fft2(D, norm="ortho"), norm="ortho").real

# ----------------------------------------------------------------------------- full CV-QFL filtering (dense)
class CVQFL:
    def __init__(self, D, lam):
        self.N = D.shape[0]; self.lam = lam; self.D = D
        self.cov0, self.r = encode_cov(D, lam)
        self.Sf = dense_qft(self.N); self.Si = dense_qft(self.N, inverse=True)
        self.cov_f = self.Sf @ self.cov0 @ self.Sf.T          # state in the Fourier domain

    def run_pass(self, rows, cols, extra_loss=1.0):
        c = loss_channel(self.cov_f, np.r_[rows, cols])
        c = self.Si @ c @ self.Si.T
        if extra_loss < 1.0:
            c = loss_channel(c, np.full(2 * self.N, extra_loss))
        return c

    def filter(self, passes, extra_loss=1.0):
        out = np.zeros((self.N, self.N)); covs = []
        for rows, cols in passes:
            c = self.run_pass(rows, cols, extra_loss); covs.append(c)
            out += decode(c, self.lam * extra_loss, self.N)
        return out, covs

# ----------------------------------------------------------------------------- metrics
def metrics(x, ref):
    rng = float(ref.max() - ref.min())
    mse = float(np.mean((x - ref) ** 2))
    psnr = 10 * np.log10(rng ** 2 / mse) if mse > 0 else np.inf
    s = _ssim(x, ref, data_range=rng, gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
    return dict(mse=mse, psnr=psnr, ssim=float(s), maxerr=float(np.max(np.abs(x - ref))))

# ----------------------------------------------------------------------------- homodyne readout (finite shots)
def sample_cross(cov, N, M, rng, chunk=100000):
    """Estimate the xx cross-block from M joint homodyne-x shots on all 2N modes."""
    Sxx = cov[:2 * N, :2 * N]
    L = np.linalg.cholesky(Sxx + 1e-12 * np.eye(2 * N))
    acc = np.zeros((N, N)); done = 0
    while done < M:
        m = min(chunk, M - done)
        X = rng.standard_normal((m, 2 * N)) @ L.T
        acc += X[:, :N].T @ X[:, N:]
        done += m
    return acc / M
