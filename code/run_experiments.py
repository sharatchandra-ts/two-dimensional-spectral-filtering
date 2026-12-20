import json, time, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import data
from cvqfl import *

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": .25, "figure.dpi": 150,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
RES = {}
rng0 = np.random.default_rng(2027)

def load(name, N=128):
    im = getattr(data, name)().astype(float)
    if im.ndim == 3: im = im.mean(2)
    im = im / im.max(); h = min(im.shape); im = im[:h, :h]; f = h // N
    return im[:f * N, :f * N].reshape(N, f, N, f).mean((1, 3))

N = 128; R = 16
D = load("camera", N)
s1 = np.linalg.svd(D, compute_uv=False)
RMAX = 1.0                                   # largest two-mode squeezing parameter r_max
lam = np.sinh(2 * RMAX) / s1[0]
RES["image"] = dict(N=N, s1=float(s1[0]), nuc=float(s1.sum()), fro=float(np.linalg.norm(D)), lam=float(lam),
                    rmax=RMAX, sq_dB=float(8.686 * RMAX), r_all_max=float(0.5 * np.arcsinh(lam * s1[0])))
q = CVQFL(D, lam)

# ------------------------------------------------------------------ E1 verification (gate-by-gate vs dense vs FFT)
Nv = 64; Dv = load("camera", Nv); lv = np.sinh(2.0) / np.linalg.svd(Dv, compute_uv=False)[0]
cv0, _ = encode_cov(Dv, lv); cg = cv0.copy()
for off in (0, Nv): gates_on_cov(cg, ct_gates(Nv), off, 2 * Nv)
Sf = dense_qft(Nv); cd = Sf @ cv0 @ Sf.T
Zg = read_Z(cg, Nv) / lv
ver = dict(N=Nv, gate_vs_dense=float(np.abs(cg - cd).max()),
           Z_vs_fft2=float(np.abs(Zg - np.fft.fft2(Dv, norm="ortho")).max()),
           symp=float(np.abs(Sf @ np.kron(np.array([[0, 1], [-1, 0]]), np.eye(2 * Nv)) @ Sf.T -
                             np.kron(np.array([[0, 1], [-1, 0]]), np.eye(2 * Nv))).max()),
           enc=float(np.abs(cv0[:Nv, Nv:2 * Nv] - lv * perm_matrix(Nv) @ Dv @ perm_matrix(Nv).T).max()),
           pp=float(np.abs(cv0[2 * Nv:3 * Nv, 3 * Nv:] + cv0[:Nv, Nv:2 * Nv]).max()))
for off in (0, Nv): gates_on_cov(cg, ct_gates(Nv), off, 2 * Nv, inverse=True)
ver["roundtrip"] = float(np.abs(decode(cg, lv, Nv) - Dv).max())
ev = np.linalg.eigvalsh(cd + 0.5j * 0 * cd)  # symmetric real
Om = np.kron(np.array([[0, 1], [-1, 0]]), np.eye(2 * Nv))
ver["min_eig_physical"] = float(np.linalg.eigvals(cd + 1j * Om).real.min())   # sigma + i Omega >= 0 (hbar=2)
RES["verify"] = ver
print("verify", ver)

# ------------------------------------------------------------------ E2 main LP / HP comparison
def run(passes, qq=q):
    out, _ = qq.filter(passes); return out
refLP = classical_filter(D, circular_mask(N, R, "lp")); refHP = classical_filter(D, circular_mask(N, R, "hp"))
lp_sq = lp_bands(N, R, 1); lp_ex = lp_bands(N, R)
hp_corner = hp_corners(N, R); hp_sqc = hp_from_lp(N, R, lp_sq); hp_ex = hp_from_lp(N, R, lp_ex)
P_EX = len(lp_ex)
cfgs = {
    "LP single-pass square (base paper)": (lp_sq, refLP, lp_sq),
    "LP exact disk": (lp_ex, refLP, lp_ex),
    "HP single-pass corners": (hp_corner, refHP, hp_corner),
    "HP complement of square": (hp_sqc, refHP, hp_sqc),
    "HP exact disk complement": (hp_ex, refHP, hp_ex),
}
main = {}; outs = {}
for k, (ps, ref, pm) in cfgs.items():
    o = run(ps); outs[k] = o
    same = classical_filter(D, mask_from_passes(pm))
    main[k] = dict(passes=len(ps), vs_circ=metrics(o, ref), vs_same=metrics(o, same))
    print(k, len(ps), main[k]["vs_circ"]["ssim"], main[k]["vs_circ"]["psnr"], main[k]["vs_same"]["maxerr"])
RES["main"] = main; RES["R"] = R; RES["p_exact"] = P_EX

# ------------------------------------------------------------------ E3 pass sweep + Parseval prediction
Dh = np.fft.fft2(D, norm="ortho")
sweep = dict(p=[], lp_ssim=[], lp_psnr=[], lp_pred=[], hp_ssim=[], hp_psnr=[], hp_pred=[], lp_meas_mse=[], hp_meas_mse=[])
rngv = float(refLP.max() - refLP.min()); rngh = float(refHP.max() - refHP.min())
for p in range(1, P_EX + 1):
    lpp = lp_bands(N, R, p); hpp = hp_from_lp(N, R, lpp)
    ml, mh = mask_from_passes(lpp), mask_from_passes(hpp)
    ol, oh = run(lpp), run(hpp)
    a, b = metrics(ol, refLP), metrics(oh, refHP)
    # Parseval: MSE = (1/N^2) sum |dM|^2 |Dhat|^2
    pl = np.sum(np.abs(ml - circular_mask(N, R, "lp")) ** 2 * np.abs(Dh) ** 2) / N ** 2
    ph = np.sum(np.abs(mh - circular_mask(N, R, "hp")) ** 2 * np.abs(Dh) ** 2) / N ** 2
    sweep["p"].append(p); sweep["lp_ssim"].append(a["ssim"]); sweep["lp_psnr"].append(a["psnr"]); sweep["lp_meas_mse"].append(a["mse"])
    sweep["hp_ssim"].append(b["ssim"]); sweep["hp_psnr"].append(b["psnr"]); sweep["hp_meas_mse"].append(b["mse"])
    sweep["lp_pred"].append(float(pl)); sweep["hp_pred"].append(float(ph))
RES["sweep"] = sweep

# ------------------------------------------------------------------ E4 radius sweep, images, gaussian filters
rad = []
for Rr in (8, 16, 24, 32):
    lpe = lp_bands(N, Rr); rl = classical_filter(D, circular_mask(N, Rr, "lp")); rh = classical_filter(D, circular_mask(N, Rr, "hp"))
    sq = metrics(run(lp_bands(N, Rr, 1)), rl); co = metrics(run(hp_corners(N, Rr)), rh)
    sqc = metrics(run(hp_from_lp(N, Rr, lp_bands(N, Rr, 1))), rh)
    ex = metrics(run(lpe), rl); exh = metrics(run(hp_from_lp(N, Rr, lpe)), rh)
    rad.append(dict(R=Rr, p=len(lpe), rank=int(np.linalg.matrix_rank(circular_mask(N, Rr))), lp_sq_ssim=sq["ssim"], lp_sq_psnr=sq["psnr"],
                    hp_corner_ssim=co["ssim"], hp_corner_psnr=co["psnr"], hp_sqc_ssim=sqc["ssim"], hp_sqc_psnr=sqc["psnr"],
                    lp_ex_maxerr=ex["maxerr"], hp_ex_maxerr=exh["maxerr"], lp_ex_ssim=ex["ssim"], hp_ex_ssim=exh["ssim"]))
RES["radius"] = rad
imgs = []
for nm in ("camera", "moon", "coins"):
    Di = load(nm, N); sv = np.linalg.svd(Di, compute_uv=False); qi = CVQFL(Di, np.sinh(2 * RMAX) / sv[0])
    rl = classical_filter(Di, circular_mask(N, R, "lp")); rh = classical_filter(Di, circular_mask(N, R, "hp"))
    a = metrics(run(lp_sq, qi), rl); b = metrics(run(hp_corner, qi), rh); c = metrics(run(lp_ex, qi), rl); d = metrics(run(hp_ex, qi), rh)
    imgs.append(dict(name=nm, nuc=float(sv.sum()), lp_sq_ssim=a["ssim"], lp_sq_psnr=a["psnr"], hp_c_ssim=b["ssim"], hp_c_psnr=b["psnr"],
                     lp_ex_err=c["maxerr"], hp_ex_err=d["maxerr"], lp_ex_ssim=c["ssim"], hp_ex_ssim=d["ssim"]))
RES["images"] = imgs
# gaussian filters (rank 1 / 2 with gains in [0,1])
sg = 10.0; ka = kabs(N); g = np.exp(-ka ** 2 / (2 * sg ** 2))
Gm = np.outer(g, g)
glp = [(g ** 2, g ** 2)]                                # T = gain^2
ghp = [((1 - g) ** 2, np.ones(N)), (g ** 2, (1 - g) ** 2)]
og, oh_ = run(glp), run(ghp)
RES["gauss"] = dict(sigma=sg, lp=metrics(og, classical_filter(D, Gm)), hp=metrics(oh_, classical_filter(D, 1 - Gm)), p_lp=1, p_hp=2)
print("gauss", RES["gauss"]["lp"]["maxerr"], RES["gauss"]["hp"]["maxerr"])

# ------------------------------------------------------------------ E5 noise: finite shots
def theory_mse(covs, lam_eff, M):
    tot = 0.0
    for c in covs:
        A = np.trace(c[:N, :N]); B = np.trace(c[N:2 * N, N:2 * N]); cr = c[:N, N:2 * N]
        tot += (A * B + np.sum(cr ** 2)) / (lam_eff ** 2 * M * N ** 2)
    return tot

def mc(passes, ref, M, trials, qq=q, extra=1.0, seed=0):
    rg = np.random.default_rng(seed); P = perm_matrix(N); res = []
    covs = [qq.run_pass(r, c, extra) for r, c in passes]
    for _ in range(trials):
        o = np.zeros((N, N))
        for c in covs:
            o += P.T @ sample_cross(c, N, M, rg) @ P / (qq.lam * extra)
        res.append(metrics(o, ref))
    return covs, res

shots = [10 ** 3, 10 ** 4, 10 ** 5]
noise = dict(M=[], lp_mc=[], hp_mc=[], lp_th=[], hp_th=[], lp_ssim=[], hp_ssim=[], lp_ssim_sd=[], hp_ssim_sd=[], lp_psnr_sd=[], hp_psnr_sd=[])
covs_lp = [q.run_pass(r, c) for r, c in lp_ex]; covs_hp = [q.run_pass(r, c) for r, c in hp_ex]
for M in shots:
    _, rl = mc(lp_ex, refLP, M, 3, seed=1); _, rh = mc(hp_ex, refHP, M, 3, seed=2)
    noise["M"].append(M)
    noise["lp_mc"].append(float(np.mean([x["psnr"] for x in rl]))); noise["hp_mc"].append(float(np.mean([x["psnr"] for x in rh])))
    noise["lp_psnr_sd"].append(float(np.std([x["psnr"] for x in rl]))); noise["hp_psnr_sd"].append(float(np.std([x["psnr"] for x in rh])))
    noise["lp_ssim"].append(float(np.mean([x["ssim"] for x in rl]))); noise["hp_ssim"].append(float(np.mean([x["ssim"] for x in rh])))
    noise["lp_ssim_sd"].append(float(np.std([x["ssim"] for x in rl]))); noise["hp_ssim_sd"].append(float(np.std([x["ssim"] for x in rh])))
    noise["lp_th"].append(float(10 * np.log10(rngv ** 2 / theory_mse(covs_lp, lam, M))))
    noise["hp_th"].append(float(10 * np.log10(rngh ** 2 / theory_mse(covs_hp, lam, M))))
    print("M", M, noise["lp_mc"][-1], noise["lp_th"][-1], noise["hp_mc"][-1], noise["hp_th"][-1])
Mgrid = np.logspace(2, 9, 36)
noise["grid_M"] = Mgrid.tolist()
noise["grid_lp"] = [float(10 * np.log10(rngv ** 2 / theory_mse(covs_lp, lam, m))) for m in Mgrid]
noise["grid_hp"] = [float(10 * np.log10(rngh ** 2 / theory_mse(covs_hp, lam, m))) for m in Mgrid]
# closed-form identity-pass formula check
ident = q.run_pass(np.ones(N), np.ones(N))
sv = np.linalg.svd(D, compute_uv=False)
cf = ((np.sum(np.sqrt(1 + (lam * sv) ** 2))) ** 2 / lam ** 2 + np.sum(D ** 2)) / N ** 2
RES["identity_closed_form"] = dict(closed=float(cf), numeric=float(theory_mse([ident], lam, 1.0)),
                                   floor=float((sv.sum() ** 2 + np.sum(D ** 2)) / N ** 2))
RES["noise"] = noise
# shots needed for target PSNR (LP / HP exact)
need = {}
for tgt in (30, 40, 50):
    ml = theory_mse(covs_lp, lam, 1.0) / (rngv ** 2 * 10 ** (-tgt / 10)); mh = theory_mse(covs_hp, lam, 1.0) / (rngh ** 2 * 10 ** (-tgt / 10))
    need[str(tgt)] = dict(lp=float(ml), hp=float(mh))
RES["shots_needed"] = need
RES["total_shots_factor"] = dict(lp=len(lp_ex), hp=len(hp_ex))

# squeezing sweep (theory at M=1e5 per pass, MC at 3 points)
rs = np.array([0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0])
sq = dict(r=rs.tolist(), dB=(8.686 * rs).tolist(), lp=[], hp=[], lp_mc=[])
for rr in rs:
    lm = np.sinh(2 * rr) / s1[0]; qq = CVQFL(D, lm)
    cl = [qq.run_pass(r, c) for r, c in lp_ex]; ch = [qq.run_pass(r, c) for r, c in hp_ex]
    sq["lp"].append(float(10 * np.log10(rngv ** 2 / theory_mse(cl, lm, 1e5)))); sq["hp"].append(float(10 * np.log10(rngh ** 2 / theory_mse(ch, lm, 1e5))))
for rr in (0.2, 1.0):
    lm = np.sinh(2 * rr) / s1[0]; qq = CVQFL(D, lm); _, rl = mc(lp_ex, refLP, 10 ** 5, 2, qq=qq, seed=5)
    sq["lp_mc"].append((rr, float(np.mean([x["psnr"] for x in rl]))))
RES["squeeze"] = sq

# loss sweep
los = dict(dB=[], lp_th=[], hp_th=[], lp_mc=[])
for dB in (0, 0.5, 1, 2, 3, 6):
    eta = 10 ** (-dB / 10)
    cl = [q.run_pass(r, c, eta) for r, c in lp_ex]; ch = [q.run_pass(r, c, eta) for r, c in hp_ex]
    los["dB"].append(dB)
    los["lp_th"].append(float(10 * np.log10(rngv ** 2 / theory_mse(cl, lam * eta, 1e5)))); los["hp_th"].append(float(10 * np.log10(rngh ** 2 / theory_mse(ch, lam * eta, 1e5))))
for dB in (2.0,):
    _, rl = mc(lp_ex, refLP, 10 ** 5, 2, extra=10 ** (-dB / 10), seed=7); los["lp_mc"].append((dB, float(np.mean([x["psnr"] for x in rl]))))
RES["loss"] = los

# ------------------------------------------------------------------ E6 static phase / splitting errors (infinite shots)
gates = ct_gates(N); G = len(gates); Lg = int(np.log2(N))
Pm = perm_matrix(N); Z0 = lam * Pm @ D @ Pm.T
def noisy_out(s, rg, M):
    def U(inv):
        return unitary_from_gates(N, gates, rg.normal(0, s, G), rg.normal(0, s, G), inverse=inv)
    U1, U2, V1, V2 = U(False), U(False), U(True), U(True)
    Z1 = (U1 @ Z0 @ U2.T) * M
    Z2 = V1 @ Z1 @ V2.T
    return Pm.T @ Z2.real @ Pm / lam
errs = dict(s=[], lp_ssim=[], hp_ssim=[], lp_psnr=[], hp_psnr=[], rel_D=[], pred=[])
MLP, MHP = circular_mask(N, R, "lp"), circular_mask(N, R, "hp")
for s in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1):
    rg = np.random.default_rng(11); a = []; b = []; rel = []
    for _ in range(8):
        ol = noisy_out(s, rg, MLP); oh = noisy_out(s, rg, MHP)
        a.append(metrics(ol, refLP)); b.append(metrics(oh, refHP))
        rel.append(np.linalg.norm(ol - refLP) / np.linalg.norm(D))
    errs["s"].append(s); errs["lp_ssim"].append(float(np.mean([x["ssim"] for x in a]))); errs["hp_ssim"].append(float(np.mean([x["ssim"] for x in b])))
    errs["lp_psnr"].append(float(np.mean([x["psnr"] for x in a]))); errs["hp_psnr"].append(float(np.mean([x["psnr"] for x in b])))
    errs["rel_D"].append(float(np.mean(rel)))
    eU = np.sqrt(3 * s ** 2 * Lg / 2)                         # first-order: sqrt((s_phi^2+2 s_th^2) log2N / 2)
    errs["pred"].append(float(2 * eU))
RES["phase"] = errs
# sanity: Z-form equals dense gate pipeline
chk = noisy_out(0.0, np.random.default_rng(0), MLP)
RES["zform_vs_dense"] = float(np.abs(chk - run(lp_ex)).max())
print("Zform check", RES["zform_vs_dense"])

# ------------------------------------------------------------------ E7 reproduce base paper (64x64 synthetic, -3 dB)
n = 64; r_, c_ = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
sig = (np.cos(2 * np.pi * 3 * r_ / n) * np.cos(2 * np.pi * 3 * c_ / n) + .5 * np.cos(2 * np.pi * 7 * r_ / n) + .5 * np.cos(2 * np.pi * 5 * c_ / n))
rgs = np.random.default_rng(0); noisy = sig + rgs.standard_normal((n, n))
snr = lambda x: float(10 * np.log10(np.sum(sig ** 2) / np.sum((x - sig) ** 2)))
Rp = 10; sv_ = np.linalg.svd(noisy, compute_uv=False); qp = CVQFL(noisy, np.sinh(2 * 0.5) / sv_[0])
sqp = lp_bands(n, Rp, 1); exp_ = lp_bands(n, Rp)
o_sq, _ = qp.filter(sqp); o_ex, _ = qp.filter(exp_)
cl_c = classical_filter(noisy, circular_mask(n, Rp)); cl_s = classical_filter(noisy, mask_from_passes(sqp))
RES["repro"] = dict(snr_in=snr(noisy), classical_circ=snr(cl_c), cv_square=snr(o_sq), cv_exact=snr(o_ex),
                    err_square_vs_squareref=float(np.abs(o_sq - cl_s).max()), err_exact_vs_circ=float(np.abs(o_ex - cl_c).max()),
                    p_exact=len(exp_), bins_sq=int(mask_from_passes(sqp).sum()), bins_circ=int(circular_mask(n, Rp).sum()),
                    ssim_sq_vs_circ=metrics(o_sq, cl_c)["ssim"])
print("repro", RES["repro"])

# ------------------------------------------------------------------ E8 resources
rows = []
for Nn in (32, 64, 128, 256, 512, 1024):
    Lg_ = int(np.log2(Nn)); qft = Nn * Lg_ // 2 * 2          # both registers
    enc = Nn * (Nn - 1)                                          # two Clements meshes
    rows.append(dict(N=Nn, qft_bs=qft, iqft_bs=qft, enc_bs=enc, tms=Nn, loss=2 * Nn,
                     depth_qft=Lg_, depth_enc=Nn, total=enc + 2 * qft, passes_R16=len(lp_bands(Nn, min(16, Nn // 4))) if Nn >= 64 else None))
RES["resources"] = rows

json.dump(RES, open("results.json", "w"), indent=1, default=float)

# ================================================================== FIGURES
# Fig 2: masks
fig, ax = plt.subplots(1, 5, figsize=(9.2, 2.1))
def show_mask(a, M, t): a.imshow(np.fft.fftshift(M), cmap="gray_r", extent=[-N / 2, N / 2, -N / 2, N / 2]); a.set_title(t, fontsize=8); a.set_xticks([-64, 0, 63]); a.set_yticks([-64, 0, 63]); a.grid(False)
show_mask(ax[0], circular_mask(N, R), "classical disk (ref.)")
show_mask(ax[1], mask_from_passes(lp_sq), "CV p=1 (square)")
show_mask(ax[2], mask_from_passes(lp_bands(N, R, 4)), "CV p=4")
show_mask(ax[3], mask_from_passes(lp_ex), f"CV p={P_EX} (exact)")
show_mask(ax[4], mask_from_passes(hp_corner), "HP single pass (corners)")
for a in ax: a.set_xlabel("$k_c$", fontsize=7)
ax[0].set_ylabel("$k_r$", fontsize=7); plt.tight_layout(); plt.savefig("figs/masks.pdf"); plt.close()

# Fig 3: images
fig, ax = plt.subplots(2, 5, figsize=(9.2, 4.0))
def im(a, x, t, rng=None, cm="gray"):
    lo, hi = (x.min(), x.max()) if rng is None else rng
    a.imshow(x, cmap=cm, vmin=lo, vmax=hi); a.set_title(t, fontsize=7.5); a.axis("off")
k1 = "LP single-pass square (base paper)"; k2 = "LP exact disk"
im(ax[0, 0], D, "input $128\\times128$")
im(ax[0, 1], refLP, "classical disk LP")
im(ax[0, 2], outs[k1], f"CV-QFL p=1\nSSIM={main[k1]['vs_circ']['ssim']:.3f}")
im(ax[0, 3], outs[k2], f"CV-QFL p={P_EX}\nSSIM={main[k2]['vs_circ']['ssim']:.4f}")
d1 = np.abs(outs[k1] - refLP); im(ax[0, 4], d1, "|error|, p=1 (max %.2f)" % d1.max(), (0, .15), "magma")
h1 = "HP single-pass corners"; h3 = "HP exact disk complement"; h2 = "HP complement of square"
hr = (refHP.min(), refHP.max())
im(ax[1, 0], refHP, "classical disk HP", hr)
im(ax[1, 1], outs[h1], f"CV corners (1 pass)\nSSIM={main[h1]['vs_circ']['ssim']:.3f}", hr)
im(ax[1, 2], outs[h2], f"CV sq.-compl. ({main[h2]['passes']} passes)\nSSIM={main[h2]['vs_circ']['ssim']:.3f}", hr)
im(ax[1, 3], outs[h3], f"CV exact ({main[h3]['passes']} passes)\nSSIM={main[h3]['vs_circ']['ssim']:.4f}", hr)
d2 = np.abs(outs[h1] - refHP); im(ax[1, 4], d2, "|error|, corners (max %.2f)" % d2.max(), (0, .15), "magma")
plt.tight_layout(); plt.savefig("figs/images.pdf"); plt.close()

# Fig 4: pass sweep
fig, ax = plt.subplots(1, 3, figsize=(9.2, 2.6)); p = sweep["p"]
ax[0].plot(p, sweep["lp_ssim"], "o-", label="low-pass"); ax[0].plot(p, sweep["hp_ssim"], "s-", label="high-pass")
ax[0].set_xlabel("circuit passes $p$"); ax[0].set_ylabel("SSIM vs classical disk"); ax[0].legend(frameon=False); ax[0].set_ylim(.8, 1.005)
lpm = np.maximum(sweep["lp_meas_mse"], 1e-30); hpm = np.maximum(sweep["hp_meas_mse"], 1e-30)
ax[1].semilogy(p, np.maximum(sweep["lp_pred"], 1e-31), "k-", lw=1.2, label="Parseval prediction")
ax[1].semilogy(p, lpm, "o", ms=4, label="measured LP"); ax[1].semilogy(p, hpm, "s", ms=4, mfc="none", label="measured HP")
ax[1].semilogy(p, np.maximum(sweep["hp_pred"], 1e-31), "k--", lw=1.0)
ax[1].set_xlabel("circuit passes $p$"); ax[1].set_ylabel("MSE vs classical disk"); ax[1].legend(frameon=False, fontsize=7)
ax[2].plot(p, np.minimum(sweep["lp_psnr"], 120), "o-"); ax[2].plot(p, np.minimum(sweep["hp_psnr"], 120), "s-")
ax[2].set_xlabel("circuit passes $p$"); ax[2].set_ylabel("PSNR (dB, capped at 120)")
plt.tight_layout(); plt.savefig("figs/sweep.pdf"); plt.close()

# Fig 5: noise
fig, ax = plt.subplots(1, 4, figsize=(11.2, 2.7))
ax[0].semilogx(noise["grid_M"], noise["grid_lp"], "-", label="LP theory"); ax[0].semilogx(noise["grid_M"], noise["grid_hp"], "--", label="HP theory")
ax[0].errorbar(noise["M"], noise["lp_mc"], noise["lp_psnr_sd"], fmt="o", ms=4, label="LP Monte-Carlo"); ax[0].errorbar(noise["M"], noise["hp_mc"], noise["hp_psnr_sd"], fmt="s", ms=4, mfc="none", label="HP Monte-Carlo")
ax[0].set_xlabel("homodyne shots per pass $M$"); ax[0].set_ylabel("PSNR vs ideal (dB)"); ax[0].legend(frameon=False, fontsize=6.5)
ax[1].semilogx(sq["dB"], sq["lp"], "o-", label="LP"); ax[1].semilogx(sq["dB"], sq["hp"], "s-", label="HP")
ax[1].plot([8.686 * x for x, _ in sq["lp_mc"]], [y for _, y in sq["lp_mc"]], "k*", ms=7, label="LP MC")
ax[1].set_xlabel("max. squeezing (dB)"); ax[1].set_ylabel("PSNR at $M=10^5$ (dB)"); ax[1].legend(frameon=False, fontsize=7)
ax[2].plot(los["dB"], los["lp_th"], "o-", label="LP"); ax[2].plot(los["dB"], los["hp_th"], "s-", label="HP")
ax[2].plot([x for x, _ in los["lp_mc"]], [y for _, y in los["lp_mc"]], "k*", ms=7, label="LP MC")
ax[2].set_xlabel("total circuit loss (dB)"); ax[2].set_ylabel("PSNR at $M=10^5$ (dB)"); ax[2].legend(frameon=False, fontsize=7)
ax[3].loglog(errs["s"], np.array(errs["rel_D"]), "o-", label="measured (LP)"); ax[3].loglog(errs["s"], errs["pred"], "k--", label="upper bound $2\\epsilon_U$")
ax[3].set_xlabel("gate-angle error $s$ (rad, rms)"); ax[3].set_ylabel("$\\|{\\rm err}\\|_F/\\|D\\|_F$"); ax[3].legend(frameon=False, fontsize=7)
plt.tight_layout(); plt.savefig("figs/noise.pdf"); plt.close()

# Fig 6: resources
fig, ax = plt.subplots(figsize=(4.2, 2.8)); Ns = np.array([r["N"] for r in rows])
ax.loglog(Ns, [r["qft_bs"] + r["iqft_bs"] for r in rows], "o-", label="QFT + inverse QFT (this work)")
ax.loglog(Ns, [r["enc_bs"] for r in rows], "s-", label="encoding interferometers (SVD)")
ax.loglog(Ns, Ns ** 2 * np.log2(Ns) / 2, "k:", label="classical 2D FFT butterflies $\\frac{N^2}{2}\\log_2 N^2$ (ref.)")
ax.set_xlabel("image side $N$ (modes per register)"); ax.set_ylabel("beam splitters"); ax.legend(frameon=False, fontsize=6.5)
plt.tight_layout(); plt.savefig("figs/resources.pdf"); plt.close()

# Fig 1: schematic
fig, ax = plt.subplots(figsize=(9.2, 2.3)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 24)
boxes = [(1, "image\n$D\\in\\mathbb{R}^{N\\times N}$\n(classical)"), (15.5, "SVD (digital)\n$\\lambda D=U\\Sigma V^T$"),
         (30, "encode: TMS($r_k$)\n+ interferom. $U$, $V$\ncross-block $=\\lambda D$"), (44.5, "CV-QFL\nCT circuit on\nboth registers"),
         (59, "filter\nLossChannel\n$T^{(r)}_i,\\,T^{(c)}_j$"), (73.5, "inverse CV-QFL\n(adjoint circuit)"), (88, "homodyne\nreadout of\n$\\sigma_{xx}$ block")]
for x, t in boxes:
    ax.add_patch(plt.Rectangle((x, 5), 11.5, 14, fc="#f4f4f4" if ("digital" in t or "image" in t) else "#e8f0fb", ec="#2b5fb3", lw=1))
    ax.text(x + 5.75, 12, t, ha="center", va="center", fontsize=6.2)
for x in (12.5, 27, 41.5, 56, 70.5, 85):
    ax.annotate("", xy=(x + 3, 12), xytext=(x, 12), arrowprops=dict(arrowstyle="->", color="k"))
ax.text(50, 1.2, "$\\hat D = \\sigma_{xx}'+i\\sigma_{xp}' = F D F^T$  \u2192  $\\hat D'=(m\\,n^T)\\circ\\hat D$  \u2192  $D' = F^\\dagger \\hat D' F^{*}$ ;  $p$ passes with different $(m,n)$ are summed",
        ha="center", fontsize=7.5)
plt.savefig("figs/pipeline.pdf", bbox_inches="tight"); plt.close()
print("DONE")
