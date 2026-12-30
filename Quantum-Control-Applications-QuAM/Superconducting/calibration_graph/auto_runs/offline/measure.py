"""Measure what a saved run really shows, straight from its raw data. The lab node's own fit is only reported, never trusted.
measure(folder) -> (step, qubit, dict of numbers). Reads files only."""
import functools, json, os, re, warnings
from pathlib import Path
import numpy as np, xarray as xr
from scipy.optimize import least_squares

warnings.filterwarnings("ignore")
STEP = {"02a_Resonator_Spectroscopy": "02a", "02b_Resonator_Spectroscopy_vs_Flux": "02b", "02c_Resonator_Spectroscopy_vs_Amplitude": "02c",
        "03a_Qubit_Spectroscopy": "03a", "04_Power_Rabi": "04", "05_T1": "T1one", "06_Ramsey": "06", "06b_T2_echo": "T2eone",
        "07a_Readout_Frequency_Optimization": "07a", "07b_IQ_Blobs": "07b", "07c_Readout_Power_Optimization": "07c",
        "05st_T1_histogram": "T1", "06st_T2e_histogram": "T2e", "06st_T2star_histogram": "T2star"}
nan = float("nan")


def noise(x):                      # point-to-point noise: not fooled by slow signals
    d = np.diff(np.asarray(x, float)); return float(np.std(d) / np.sqrt(2)) + 1e-30


def smooth(x, n):
    return np.convolve(np.pad(np.asarray(x, float), n // 2, mode="edge"), np.ones(n) / n, "valid")[:len(x)]


def swing(x, n=5):                 # signal size over noise; pure noise gives about 1-3
    s = smooth(x, n)[n // 2:len(x) - n // 2]; return float((s.max() - s.min()) / noise(x))


def quadrature(I, Q):              # rotate IQ so that all of the change is in one real trace
    c = np.asarray(I, float) + 1j * np.asarray(Q, float); c = c - c.mean(); a = .5 * np.angle((c ** 2).sum())
    return (c * np.exp(-1j * a)).real


def opref(ops, name):
    o = ops.get(name)
    while isinstance(o, str) and o.startswith("#./"): o = ops.get(o[3:])
    return o if isinstance(o, dict) else {}


def state_facts(folder, q):
    """Settings stored with the run. The node saves the state AFTER its own update."""
    try: s = json.loads((Path(folder) / "quam_state" / "state.json").read_text(encoding="utf-8"))
    except Exception: return {}
    x = s["qubits"].get(q)
    if not x: return {}
    out = {}
    try: w = json.loads((Path(folder) / "quam_state" / "wiring.json").read_text(encoding="utf-8"))["wiring"]["qubits"][q]
    except Exception: w = {}
    for ch, k, e in (("f01", "xy", "xy"), ("ro", "rr", "resonator")):
        try:
            p = w[k]["opx_output"].split("/ports/")[1].split("/"); o = s["ports"]
            for i in p: o = o[i]
            out[ch + "_lo"] = o["upconverter_frequency"]; out[ch + "_after"] = o["upconverter_frequency"] + x[e]["intermediate_frequency"]
        except Exception: pass
    pi = opref(x["xy"]["operations"], "x180"); out["pi_amp_after"] = pi.get("amplitude"); out["pi_len"] = pi.get("length")
    out["ro_amp_after"] = opref(x["resonator"]["operations"], "readout").get("amplitude")
    out["T1_state"], out["T2s_state"], out["T2e_state"] = x.get("T1"), x.get("T2ramsey"), x.get("T2echo")
    out["z_offset"] = (x.get("z") or {}).get("independent_offset")
    return out


# ---------------------------------------------------------------- fits
def fit_decay(t, y):
    """A exp(-t/T) + B, best of several starts. Returns T, its error, and how much of the swing is left at the end."""
    t = np.ascontiguousarray(t, float); y = np.asarray(y, float)
    def lin(T): M = np.column_stack([np.exp(-t / T), np.ones_like(t)]); c = np.linalg.lstsq(M, y, rcond=None)[0]; return M @ c, c
    G, B = decay_bases(t.tobytes(), t[-1] / 400 * 1.01, t[-1] * 49, 60); cost = np.sum(y ** 2) - np.sum((B @ y) ** 2, axis=1); best = None      # every T at once, then polish the best valleys
    for k in [k for k in range(len(G)) if cost[k] <= cost[max(0, k - 1)] and cost[k] <= cost[min(len(G) - 1, k + 1)]][:4]:
        r = least_squares(lambda p: lin(p[0])[0] - y, [G[k]], bounds=([t[-1] / 400], [t[-1] * 50]), x_scale=[G[k]])
        if best is None or r.cost < best[0]: best = (r.cost, r.x[0], lin(r.x[0])[1], r.jac)
    cost, T, c, J = best; s2 = 2 * cost / max(1, len(y) - 3); h = float((J.T @ J)[0, 0])
    A = abs(c[0]) * (np.exp(-t[0] / T) - np.exp(-t[-1] / T))
    return T, (np.sqrt(s2 / h) if h > 0 else np.inf), A / np.sqrt(s2)


@functools.lru_cache(64)
def decay_bases(tb, lo, hi, n):    # orthonormal (decay, constant) pair for a range of T, shared by all repetitions
    t = np.frombuffer(tb); G = np.geomspace(lo, hi, n); return G, np.array([np.linalg.qr(np.column_stack([np.ones_like(t), np.exp(-t / T)]))[0].T for T in G])


@functools.lru_cache(16)
def phases(tb, lo, hi, step): t = np.frombuffer(tb); fr = np.arange(lo, hi, step); return fr, np.exp(-2j * np.pi * np.outer(fr, t))


def decay_cost(t, y):              # squared misfit left by the best plain decay
    y = y - y.mean(); w = t[-1] - t[0]; _, B = decay_bases(t.tobytes(), w / 60, w * 10, 50); return float(np.sum(y ** 2) - np.sum((B @ y) ** 2, axis=1).max())


def fringe(t, y, fmax=None):
    """Strongest oscillation: frequency, T2*, and height over noise. Also a second line if there is one."""
    t = np.ascontiguousarray(t, float); y = np.asarray(y, float); dt = np.median(np.diff(t)); fmin = 1.0 / (t[-1] - t[0]); ny = .5 / dt; best = None
    fr, E = phases(t.tobytes(), fmin * .5, ny, fmin / 8)
    def lin(T, f):
        e = np.exp(-t / T); M = np.column_stack([np.ones_like(t), e, e * np.cos(2 * np.pi * f * t), e * np.sin(2 * np.pi * f * t)])
        c = np.linalg.lstsq(M, y, rcond=None)[0]; return M @ c, c
    n = noise(y); starts = []
    for T in np.geomspace((t[-1] - t[0]) / 20, (t[-1] - t[0]), 5):      # decaying window = matched filter for a decaying fringe
        w = np.exp(-t / T); yy = y - np.sum(y * w) / w.sum(); P = np.abs(E @ (yy * w)) / np.sqrt((w ** 2).sum())
        P[fr < fmin * 1.2] = 0; i = int(P.argmax()); starts.append((P[i], T, fr[i], P))
    for _, T, f, P in sorted(starts, key=lambda v: -v[0])[:3]:
        r = least_squares(lambda p: lin(*p)[0] - y, [T, f], bounds=([dt, fmin * .3], [(t[-1] - t[0]) * 20, ny]), x_scale=[T, fmin])
        if best is None or r.cost < best[0]: best = (r.cost, r.x[0], r.x[1], lin(*r.x)[1])
    cost, T, f, c = best; amp = float(np.hypot(c[2], c[3])); resid = np.sqrt(2 * cost / max(1, len(y) - 6))
    score = np.sqrt(max(0.0, decay_cost(t, y) - 2 * cost)) / max(resid, n * .5)      # how much better than a plain decay with no oscillation
    P = max(starts, key=lambda v: v[0])[3].copy(); top = P.max(); P[np.abs(fr - f) < 1.5 * max(fmin, 1 / (np.pi * T))] = 0
    return dict(f=float(f), T=float(T), score=float(score), amp=amp, noise=n, second=float(P.max() / top), f2=float(fr[P.argmax()]), dt=float(dt))


# ---------------------------------------------------------------- one function per step; all frequencies in Hz, times in us
def m02a(ds, q, d, p, st):
    y = ds.IQ_abs.sel(qubit=q).values; f = ds.freq_full.sel(qubit=q).values; s = smooth(y, 5); b = np.percentile(y, 80)
    i = int(np.argmin(s)); return dict(dip_f=float(f[i]), dip_z=float((b - s[i]) / (noise(y) / np.sqrt(5))), edge=float(min(i, len(f) - 1 - i) / len(f)),
                                       node_f=st.get("ro_after", nan), node_miss=abs(st.get("ro_after", nan) - f[i]), moved=float(f[i] - f.mean()))


def dips(v, f, n):                 # dip position per row, on a map normalised row by row
    v = v / np.median(v, axis=1, keepdims=True); s = np.apply_along_axis(smooth, 1, v, n); i = s.argmin(1)
    z = (np.median(v, axis=1) - s.min(1)) / (np.array([noise(r) for r in v]) / np.sqrt(n)); return f[i], z, i


def m02b(ds, q, d, p, st):
    v = ds.IQ_abs.sel(qubit=q).transpose("flux", "freq").values; f = ds.freq.values.astype(float); x = ds.flux.values.astype(float)
    pos, z, _ = dips(v, f, 5); ps = smooth(pos, 5); n = noise(pos); fr = d.get("fit_results", {}).get(q, {})
    best = None                    # a cosine in flux: period and sweet spot
    for per in np.geomspace(np.ptp(x) / 6, np.ptp(x) * 2, 240):
        M = np.column_stack([np.ones_like(x), np.cos(2 * np.pi * x / per), np.sin(2 * np.pi * x / per)]); c, *_ = np.linalg.lstsq(M, ps, rcond=None); r = np.sum((M @ c - ps) ** 2)
        if best is None or r < best[0]: best = (r, per, c)
    r, per, c = best; r2 = 1 - r / (np.sum((ps - ps.mean()) ** 2) + 1e-30); off = per * np.arctan2(c[2], c[1]) / (2 * np.pi)
    get = lambda k: float(fr[k]) if isinstance(fr.get(k), (int, float)) else nan
    return dict(mod=float(np.percentile(ps, 97) - np.percentile(ps, 3)), mod_noise=n, period=float(per), offset=float(off), wave_r2=float(r2), periods_seen=float(np.ptp(x) / per),
                dip_z=float(np.median(z)), node_offset=get("offset"), node_period=get("dv_phi0"))


def m02c(ds, q, d, p, st):
    v = ds.IQ_abs.sel(qubit=q).transpose("power_dbm", "freq").values; f = ds.freq_full.sel(qubit=q).values; P = ds.power_dbm.values.astype(float)
    pos, z, i = dips(v, f, 5); good = z > 6; k = max(4, len(P) // 6)
    def group(sel):                # average rows first: the weakest powers are noisy one by one
        if sel.sum() < 2: return nan, 0.0
        a, zz, _ = dips((v / np.median(v, axis=1, keepdims=True))[sel].mean(0)[None], f, 5); return float(a[0]), float(zz[0])
    o = np.argsort(P); usable = [j for j in o if good[j]]; lo = np.zeros(len(P), bool); hi = lo.copy()
    lo[usable[:2 * k]] = True; hi[o[-k:]] = True; fl, zl = group(lo); fh, zh = group(hi)
    mid = .5 * (fl + fh); hist = [P[j] for j in usable if (pos[j] - mid) * np.sign(fl - fh) > 0]
    return dict(dressed=fl, bare=fh, chi_shift=fl - fh, dressed_z=zl, bare_z=zh, step_f=float(np.median(np.diff(f))), edge=float(min(i[o[-1]], len(f) - 1 - i[o[-1]]) / len(f)),
                last_dressed_dbm=float(max(hist)) if hist else nan, p_max=float(P.max()), node_ro_amp=st.get("ro_amp_after") or nan)


def m03a(ds, q, d, p, st):
    I, Q = ds.I.sel(qubit=q).values, ds.Q.sel(qubit=q).values; f = ds.freq_full.sel(qubit=q).values; c = I + 1j * Q
    y = np.abs(c - np.median(I) - 1j * np.median(Q)); n = (noise(I) + noise(Q)) / 2; best = (0, 0, 1); rows = []
    for w in (1, 3, 5, 9):         # line of unknown width: matched boxcars on the complex signal
        if w * 8 > len(f): continue
        sI, sQ = smooth(I - np.median(I), w), smooth(Q - np.median(Q), w); z = np.hypot(sI, sQ) / (n / np.sqrt(w)); m = max(1, w // 2); z[:m] = z[-m:] = 0
        if w == 1:                 # a single point can be a glitch: it must have a neighbour
            nb = np.maximum(np.r_[z[1:], 0], np.r_[0, z[:-1]]); z = np.where(nb > 2, z, 0)
        rows.append((w, z)); i = int(z.argmax())
        if z[i] > best[0]: best = (float(z[i]), i, w)
    z, i, w = best; step = float(np.median(np.diff(f))); near = slice(max(0, i - 2 * w), i + 2 * w + 1); yy = y[near]; ff = f[near]; g = yy > .4 * yy.max()
    fpk = float(np.sum(ff[g] * yy[g]) / yy[g].sum()) if g.any() else float(f[i]); above = smooth(y, 3) > .5 * smooth(y, 3)[near].max()
    a = b = i
    while a > 0 and above[a - 1]: a -= 1
    while b < len(f) - 1 and above[b + 1]: b += 1
    zz = dict(rows)[w].copy(); guard = max(4 * w, 2 * (b - a) + 2, 4); zz[max(0, i - guard):i + guard + 1] = 0; j = int(zz.argmax())
    fr = d.get("fit_results", {}).get(q, {}); node = fr.get("drive_freq") if fr.get("fit_successful") else None
    fa = float(p.get("operation_amplitude_factor") or 1)
    return dict(z=z, peak_f=fpk, width=float((b - a + 1) * step), points_on_line=int(b - a + 1), second_z=float(zz[j]), second_f=float(f[j]), centre=float(f.mean()), span=float(np.ptp(f)),
                step=step, node_f=float(node) if node else nan, node_miss=abs(float(node) - fpk) if node else nan, moved=fpk - float(f.mean()), edge=float(min(i, len(f) - 1 - i) / len(f)), drive=fa)


def m04(ds, q, d, p, st):
    v = ds.isel(N=0) if "N" in ds.dims else ds; y = quadrature(v.I.sel(qubit=q).values, v.Q.sel(qubit=q).values); a = ds.abs_amp.sel(qubit=q).values.astype(float); fac = ds.amp.values.astype(float)
    best = None; amax = a.max(); n = noise(y)
    def lin(A, k): e = np.exp(-(a / amax) * k); M = np.column_stack([np.ones_like(a), e * np.cos(np.pi * a / A)]); c = np.linalg.lstsq(M, y, rcond=None)[0]; return M @ c, c
    for A in np.geomspace(amax / 25, amax * 3, 60):
        for k in (0.0, 1.0, 2.5, 5.0):
            r = np.sum((lin(A, k)[0] - y) ** 2)
            if best is None or r < best[0]: best = (r, A, k)
    r = least_squares(lambda x: lin(*x)[0] - y, best[1:], bounds=([amax / 60, 0], [amax * 5, 6]), x_scale=[best[1], 1]); A, k = r.x; m, c = lin(A, k); flat = np.sum((y - y.mean()) ** 2)
    s2 = 2 * r.cost / max(1, len(y) - 4)
    try: err = float(np.sqrt(np.linalg.pinv(r.jac.T @ r.jac)[0, 0] * s2))
    except Exception: err = np.inf
    node = d.get("fit_results", {}).get(q, {}).get("Pi_amplitude"); start = float(np.median(a[fac > 0] / fac[fac > 0]))
    return dict(snr=swing(y), pi_amp=float(A), pi_err=err / A, reach=float(A / amax), r2=float(1 - 2 * r.cost / flat), contrast=float(2 * abs(c[1]) / n), pi_start=start, amp_max=float(amax), pi_len=st.get("pi_len") or nan,
                node_pi=float(node) if isinstance(node, (int, float)) else nan, node_miss=abs(float(node) / A - 1) if isinstance(node, (int, float)) else nan, change=float(A / start - 1), damping=float(k), misfit=float(np.sqrt(s2) / n))


def m06(ds, q, d, p, st):
    t = ds.time.values.astype(float); t = t * (1e-3 if t.max() > 500 else 1); vd = float(p.get("frequency_detuning_in_mhz") or 0); x = ds.sel(qubit=q); R = {}
    for s in ds.sign.values: R[float(s)] = fringe(t, quadrature(x.I.sel(sign=s).values, x.Q.sel(sign=s).values))
    if 1.0 not in R or -1.0 not in R: R = {1.0: list(R.values())[0], -1.0: list(R.values())[-1]}
    a, b = R[1.0], R[-1.0]; tol = max(2 / (t[-1] - t[0]) * .5, .5 / (np.pi * min(a["T"], b["T"]) + 1e-9), .02)
    cand = []                      # |fp|=|vd-off|, |fm|=|vd+off|: try both signs of each
    for sa in (1, -1):
        for sb in (1, -1): o1, o2 = vd - sa * a["f"], sb * b["f"] - vd; cand.append((abs(o1 - o2), (o1 + o2) / 2))
    miss, off = min(cand, key=lambda c: (round(c[0], 3), abs(c[1]))); T = float(np.median([a["T"], b["T"]])); win = float(t[-1] - t[0]); fmax = max(a["f"], b["f"])
    dbl = min(min(abs(abs(2 * vd - o) - a["f"]) + abs(abs(2 * vd + o) - b["f"]) for o in (2 * vd - a["f"], 2 * vd + a["f"])), 9.0) if vd else 9.0      # two-photon line: phase advances twice as fast
    fr = d.get("fit_results", {}).get(q, {}).get("freq_offset"); node = float(fr) * 1e-6 if isinstance(fr, (int, float)) else nan; fa = st.get("f01_after")
    return dict(score=min(a["score"], b["score"]), score_best=max(a["score"], b["score"]), f_plus=a["f"], f_minus=b["f"], offset=float(off), sign_miss=float(miss), sign_tol=float(tol), doubled=float(dbl), T2s=T, T_ratio=float(max(a["T"], b["T"]) / min(a["T"], b["T"])),
                window=win, fringes=float(min(T * 2, win) * min(a["f"], b["f"])), points_per_fringe=float(1 / (fmax * a["dt"])), virtual=vd, node_offset=node, node_miss=abs(node - off), second=float(max(a["second"], b["second"])),
                drive_f=(fa + float(fr)) if fa and isinstance(fr, (int, float)) else (fa or nan), n_points=len(t))


def blobs(Ig, Qg, Ie, Qe):
    g, e = Ig + 1j * Qg, Ie + 1j * Qe; g, e = g[np.isfinite(g)], e[np.isfinite(e)]; u = np.median(e.real) - np.median(g.real) + 1j * (np.median(e.imag) - np.median(g.imag)); D = abs(u); u = u / (D + 1e-30)
    a, b = (g * np.conj(u)).real, (e * np.conj(u)).real; h = np.linspace(min(a.min(), b.min()), max(a.max(), b.max()), 400); F = np.array([(np.mean(a < k) + np.mean(b >= k)) / 2 for k in h])
    return float(100 * F.max()), float(D / np.sqrt((a.var() + b.var()) / 2))


def m07a(ds, q, d, p, st):
    x = ds.sel(qubit=q); D = np.hypot(x.I_e - x.I_g, x.Q_e - x.Q_g).values; f = x.freq_full.values if "freq_full" in x.coords else x.freq.values; w = 5; s = smooth(D, w)
    n = np.sqrt(sum(noise(x[k].values) ** 2 for k in ("I_e", "I_g", "Q_e", "Q_g")) / 2) / np.sqrt(w); i = int(s.argmax())
    return dict(sep_z=float(s[i] / n), best_f=float(f[i]), moved=float(f[i] - f.mean()), edge=float(min(i, len(f) - 1 - i) / len(f)), gain=float(s[i] / (s[len(s) // 2] + 1e-30)), node_f=st.get("ro_after", nan), node_miss=abs(st.get("ro_after", nan) - f[i]))


def m07c(ds, q, d, p, st):
    x = ds.sel(qubit=q); A = ds.readout_amp.sel(qubit=q).values; F = []
    for k in range(len(A)): v = x.isel(amplitude=k); F.append(blobs(v.I.isel(state=0).values, v.Q.isel(state=0).values, v.I.isel(state=1).values, v.Q.isel(state=1).values)[0])
    s = smooth(F, 3); i = int(np.argmax(s)); r = d.get("results", {}).get(q, {})
    return dict(best_amp=float(A[i]), best_F=float(s[i]), edge=float(min(i, len(A) - 1 - i) / len(A)), at_top=bool(i >= len(A) - 2), at_bottom=bool(i <= 1), start_amp=float(np.median(A / ds.amplitude.values)),
                node_amp=float(r["best_amp"]) if isinstance(r.get("best_amp"), (int, float)) else nan, node_F=float(r["fidelity"]) if isinstance(r.get("fidelity"), (int, float)) else nan)


def m07b(ds, q, d, p, st):
    x = ds.sel(qubit=q); F, sep = blobs(x.I_g.values, x.Q_g.values, x.I_e.values, x.Q_e.values); r = d.get("results", {}).get(q, {}).get("fidelity")
    return dict(F=F, sep=sep, node_F=float(r) if isinstance(r, (int, float)) else nan)


def mdecay(kind):
    def fn(ds, q, d, p, st):
        t = ds.idle_time.values.astype(float); t = t * (1e-3 if t.max() > 1000 else 1); arm = 1.0; x = ds.sel(qubit=q)
        Y = x.state.transpose("iteration", "idle_time").values if "state" in ds else quadrature(x.I.values, x.Q.values)[None]; y = Y.mean(0)
        if kind == "T2e" and t.max() * 1.0 <= float(p.get("max_wait_time_in_ns", 1e9)) * 1e-3 * 1.2: arm = 2.0       # axis holds one arm: total echo time is twice it
        t = t * arm; o = np.argsort(t); t, y, Y = t[o], y[o], Y[:, o]; T, e, z = fit_decay(t, y); per = np.array([fit_decay(t, r)[0] for r in Y]) if len(Y) > 1 else np.array([T])
        ok = (per < 3 * t[-1]) & (per > t[1]); s = next((d[k].get(q, {}) for k in ("t1_stats", "t2_stats") if k in d), {}); key = {"T1": "T1_state", "T2e": "T2e_state"}[kind]
        mu = s.get("mu_us"); mu = float(mu) if isinstance(mu, (int, float)) else ((st.get(key) or nan) * 1e6)
        k = max(3, len(y) // 10); lin = np.polyfit(t, y, 1); wig = fringe_left(t, y, T)
        return dict(T=float(T), T_err=float(e / T), z=float(z), window=float(t[-1]), window_ratio=float(t[-1] / T), median=float(np.median(per[ok])) if ok.any() else nan, spread=float(1.4826 * np.median(np.abs(per[ok] - np.median(per[ok]))) / np.median(per[ok])) if ok.sum() > 3 else 0.0,
                    n_ok=int(ok.sum()), n_rep=len(Y), node_T=mu, node_miss=abs(mu / T - 1), ripple=wig, arm=arm)
    return fn


def fringe_left(t, y, T):          # structure left after a plain decay is removed, in units of noise
    M = np.column_stack([np.exp(-t / T), np.ones_like(t)]); r = y - M @ np.linalg.lstsq(M, y, rcond=None)[0]; return float(np.std(smooth(r, 3)) / (noise(y) / np.sqrt(3)))


def mT2star(ds, q, d, p, st):
    t = ds.idle_time.values.astype(float); t = t * (1e-3 if t.max() > 1000 else 1); Y = ds.state.sel(qubit=q).transpose("iteration", "idle_time").values; R = [fringe(t, r) for r in Y]
    sc = np.array([r["score"] for r in R]); T = np.array([r["T"] for r in R]); f = np.array([r["f"] for r in R]); win = t[-1] - t[0]; good = (sc > 5) & (T < 3 * win) & (f * np.minimum(2 * T, win) > 1.0)
    s = d.get("t2*_stats", {}).get(q, {}).get("mu_us"); mu = float(s) if isinstance(s, (int, float)) else nan; med = float(np.median(T[good])) if good.any() else nan; vd = float(p.get("frequency_detuning_in_mhz") or 0)
    sec = np.array([r["second"] for r in R]); mean = Y.mean(0); g = fringe(t, mean); e = np.exp(-t / g["T"]); X = np.column_stack([np.ones_like(t), e, e * np.cos(2 * np.pi * g["f"] * t), e * np.sin(2 * np.pi * g["f"] * t)])
    left = float(np.std(mean - X @ np.linalg.lstsq(X, mean, rcond=None)[0]) / (np.median([r["noise"] for r in R]) / np.sqrt(len(Y))))      # what one frequency cannot explain; 1 = nothing
    return dict(mean_misfit=left, osc_fraction=float(good.mean()), score=float(np.median(sc)), median=med, spread=float(1.4826 * np.median(np.abs(T[good] - med)) / med) if good.sum() > 3 else nan, window=float(win), fringe=float(np.median(f[good])) if good.any() else nan,
                fringe_jump=float(np.std(f[good])) if good.sum() > 3 else nan, off_virtual=float(abs(np.median(f[good]) - vd)) if good.any() else nan, virtual=vd, split_fraction=float((sec[good] > .6).mean()) if good.any() else nan, n_rep=len(Y), node_T=mu, node_miss=abs(mu / med - 1) if med == med else nan,
                points_per_fringe=float(1 / (np.median(f) * np.median(np.diff(t)))))


FN = {"02a": m02a, "02b": m02b, "02c": m02c, "03a": m03a, "04": m04, "06": m06, "07a": m07a, "07b": m07b, "07c": m07c, "T1": mdecay("T1"), "T2e": mdecay("T2e"), "T1one": mdecay("T1"), "T2eone": mdecay("T2e"), "T2star": mT2star}


def step_of(folder):
    return STEP.get(re.sub(r"^#\d+_|_\d{6}$", "", os.path.basename(str(folder).rstrip("/\\"))))


def measure(folder, qubit=None):
    """List of (step, qubit, numbers) - one entry per qubit in the run."""
    step = step_of(folder)
    if step is None: return []
    d = json.loads((Path(folder) / "data.json").read_text(encoding="utf-8")); p = d.get("initial_parameters", {})
    with xr.open_dataset(Path(folder) / "ds.h5") as ds:
        ds = ds.load(); qs = [str(x) for x in np.atleast_1d(ds.qubit.values)]; out = []
        for q in qs:
            if qubit and q != qubit: continue
            st = state_facts(folder, q); m = FN[step](ds, q, d, p, st); m.update({k: v for k, v in st.items() if k not in m}); m["averages"] = p.get("num_averages") or p.get("num_runs"); m["params"] = p
            out.append((step, q, m))
    return out
