"""Closed-loop test without hardware: virtual qubits with known truth, measured through measure.py and steered by rules.yaml.
python simulate.py [N]      A run counts as WRONG when the autopilot finishes and reports a value that is not the truth."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")      # many workers: one thread each
import collections, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, xarray as xr
from decide import *
import measure as M

KINDS = ["normal", "normal", "wrong_pi", "f01_off", "two_photon", "f12", "weak_drive", "split", "short_T2s", "long_T1", "unknown_f01", "dead", "flat_flux", "glitches", "neighbour", "known_moved", "unlisted", "warm", "small_split", "f01_jump", "f01_jump2", "stale_T1"]


class Chip:
    def __init__(self, seed, kind):
        r = self.r = np.random.default_rng(seed); self.kind = kind; U = r.uniform
        self.f01 = U(2.9, 4.3) * 1e9; self.alpha = U(140, 260) * 1e6; self.T1 = U(8, 28) if kind != "long_T1" else U(35, 60); self.T2e = self.T1 * U(.8, 1.7); self.T2s = min(U(3, 14), .8 * self.T2e)
        if kind == "short_T2s": self.T2s = U(.7, 1.6)
        self.A40 = U(.08, .5); self.L0 = 40                                                    # pi amplitude at 40 ns
        if kind == "weak_drive": self.A40 = U(3, 12); self.L0 = 400
        self.split = U(.15, .4) if kind == "split" else U(.03, .14) if kind == "small_split" else 0.0; self.p12 = .25 if kind == "warm" else U(.03, .15); self.T1_used = NAN;  self.nb = self.f01 + U(30, 90) * 1e6 * r.choice([-1, 1]); self.xt = {"neighbour": .15, "known_moved": .5, "unlisted": .5}.get(kind, 0.0)
        self.fr = U(5.2, 6.0) * 1e9; self.chi = U(.6, 4) * 1e6; self.punch = U(-30, -15); self.ro_best = U(-1.2, 1.2) * 1e6; self.a_opt = U(.006, .03); self.snr = U(2.2, 6)
        self.zper, self.zoff, self.zmod = U(.8, 1.5), U(-.15, .15), 0.0 if kind == "flat_flux" else U(1, 2.5) * 1e6; self.s0 = U(1.5, 3.5) if kind != "warm" else .6; self.log = []
    def lines(self):               # frequency, strength relative to f01, photons
        return [(self.f01, 1.0, 1), (self.f01 - self.alpha, .35, 1), (self.f01 - self.alpha / 2, 1.0, 2), (self.nb, self.xt, 1)] if self.kind != "dead" else []
    def rabi(self, amp, L, strength, photons):       # MHz
        w = strength * amp / (self.A40 * 40) * 500
        return w if photons == 1 else w * w / (self.alpha / 1e6 * 1.4)
    def excite(self, f, amp, L):   # population after a pulse of L ns
        p = np.zeros(np.broadcast(f, amp).shape)      # 1-2 line: only the thermal population takes part
        for fl, s, n in self.lines():
            w = self.rabi(amp, L, s, n); D = (f - fl) / 1e6 * n; g = np.hypot(w, D) + 1e-12; top = self.p12 if fl == self.f01 - self.alpha else 1.0
            p = 1 - (1 - p) * (1 - top * (w / g) ** 2 * (.5 - .5 * np.cos(2 * np.pi * g * L / 1000) * np.exp(-L / 1000 / (2 * self.T2s))))
        return p
    def iq(self, P, avg, dims, co, extra=()):
        n = self.s0 / np.sqrt(avg); th = .7; z = lambda: self.r.normal(0, n, np.shape(P)); I, Q = P * np.cos(th) + z(), P * np.sin(th) + z()
        if self.kind == "glitches" and np.size(P) > 50 and self.r.random() < .4: I.flat[self.r.integers(np.size(P))] += 9 * n
        return xr.Dataset({"I": (("qubit",) + dims, I[None]), "Q": (("qubit",) + dims, Q[None]), **dict(extra)}, {"qubit": ["q"], **co})

    def run(self, step, P, mem):
        r = self.r; self.T1_used = mem.T1
        if step == "T1" and self.kind.startswith("f01_jump"): self.f01 += (.25 if self.kind == "f01_jump" else 2 * round(min(4, max(.25, 7 / max(2, 3.5 * mem.T2s))), 3)) * 1e6; self.kind = "jumped"
        avg = P.get("num_averages", 1); st = dict(f01_after=mem.f01, pi_len=mem.pi_len, ro_after=mem.ro_f, ro_amp_after=mem.ro_amp); d = {"fit_results": {"q": {"freq_offset": 0.0}}}; key = {"search": "03a", "above": "03a", "final": "06"}.get(step, step)
        if step in ("02a", "02c", "02b", "03a", "search", "above", "07a"): df = np.arange(-P["frequency_span_in_mhz"] / 2, P["frequency_span_in_mhz"] / 2, P["frequency_step_in_mhz"]) * 1e6
        shift = 0 if self.kind == "flat_flux" else self.zmod / 2 * (np.cos(2 * np.pi * (0 - self.zoff) / self.zper) - 1)
        dip = lambda f, c, w=.5e6: 1 - .85 / (1 + ((f - c) / w) ** 2)
        if step == "02a": f = mem.ro_f + df; ds = xr.Dataset({"IQ_abs": (("qubit", "freq"), (dip(f, self.fr) + r.normal(0, .6 / np.sqrt(avg), len(f)))[None])}, {"qubit": ["q"], "freq": df, "freq_full": (("qubit", "freq"), f[None])})
        elif step == "02c":
            f = mem.ro_f + df; pw = np.linspace(P["min_power_dbm"], P["max_power_dbm"], P["num_power_points"]); c = np.where(pw < self.punch, self.fr, self.fr - (self.chi if self.kind != "dead" else 0)); v = np.array([dip(f, a) + r.normal(0, 25 / np.sqrt(avg) * 10 ** (-(b + 30) / 20) * .1, len(f)) for a, b in zip(c, pw)])
            ds = xr.Dataset({"IQ_abs": (("qubit", "power_dbm", "freq"), v[None])}, {"qubit": ["q"], "power_dbm": pw, "freq": df, "freq_full": (("qubit", "freq"), f[None])})
        elif step == "02b":
            x = np.linspace(P["min_flux_offset_in_v"], P["max_flux_offset_in_v"], P["num_flux_points"]); v = np.array([dip(df, self.zmod / 2 * (np.cos(2 * np.pi * (a - self.zoff) / self.zper) - 1)) + r.normal(0, .8 / np.sqrt(avg), len(df)) for a in x])
            ds = xr.Dataset({"IQ_abs": (("qubit", "flux", "freq"), v[None])}, {"qubit": ["q"], "flux": x, "freq": df})
        elif key == "03a":
            f = P.get("centre_hz", mem.f01) + df; a = P["operation_amplitude_factor"] * .1; assert P["operation_amplitude_factor"] * mem.sat_amp <= 1; y = np.zeros(len(f))
            for fl, s, n in self.lines():
                w = self.rabi(a, 0, s, n); top = self.p12 if fl == self.f01 - self.alpha else .5
                for off in ((-self.split / 2, self.split / 2) if self.split and fl == self.f01 else (0,)): y = np.maximum(y, top * w ** 2 / (w ** 2 + .02 + (n * (f - fl) / 1e6 - off) ** 2))
            ds = self.iq(y, avg, ("freq",), {"freq": df}); ds = ds.assign_coords(freq_full=(("qubit", "freq"), f[None]))
        elif step == "04":
            k = np.arange(P["min_amp_factor"], P["max_amp_factor"] + 1e-9, P["amp_factor_step"]); a = k * mem.pi_amp; assert a.max() <= 1.0; ds = self.iq(self.excite(mem.f01, a, mem.pi_len), avg, ("amp",), {"amp": k}); ds = ds.assign_coords(abs_amp=(("qubit", "amp"), a[None]))
        elif key in ("06", "T2star"):
            t = np.linspace(P["min_wait_time_in_ns"] if key == "06" else 16, P["max_wait_time_in_ns"], P.get("num_time_points", 150)) / 1000; vd = P["frequency_detuning_in_mhz"]
            def trace(s, drift=0.0):
                y = np.full(len(t), .5)
                for fl, st_, n in self.lines():
                    w = self.rabi(mem.pi_amp / 2, 0, st_, n) * (2 if n == 2 else 1); D = (fl - mem.f01) / 1e6 + drift; V = np.sin(np.pi * min(1.5, w * mem.pi_len / 500) / 2 * 1.0) ** 2 / (1 + (n * D / (w + 1e-9)) ** 2)
                    if fl == self.f01 - self.alpha: V *= self.p12
                    for off in ((-self.split, self.split) if self.split and fl == self.f01 else (0,)): y = y - V * (.25 if self.split and fl == self.f01 else .5) * np.cos(2 * np.pi * n * (vd - s * (D + off)) * t) * np.exp(-t / self.T2s)
                return y
            if key == "06": ds = self.iq(np.array([trace(1), trace(-1)]), avg, ("sign", "time"), {"sign": [1, -1], "time": t * 1000})
            else: Y = np.array([trace(1, r.normal(0, .01)) for _ in range(100)]); ds = xr.Dataset({"state": (("qubit", "iteration", "idle_time"), (Y + r.normal(0, .75 / np.sqrt(avg), Y.shape))[None])}, {"qubit": ["q"], "iteration": range(100), "idle_time": t * 1000})
        elif step in ("T1", "T2e"):
            t = np.unique(np.geomspace(16, P["max_wait_time_in_ns"], 94) // 4 * 4) if P["time_scale"] == "log" else np.linspace(16, P["max_wait_time_in_ns"], 94); V = float(self.excite(mem.f01, np.array([mem.pi_amp]), mem.pi_len)[0]); T = self.T1 if step == "T1" else self.T2e / 2
            k = np.exp(-(t / 1000 + 10 * mem.T1) / self.T1)                  # population left over from the shot before
            y = V / (1 - (1 - 2 * V) * k) * np.exp(-t / 1000 / T) if step == "T1" else .5 + .5 * V * np.exp(-t / 1000 / T); ds = xr.Dataset({"state": (("qubit", "iteration", "idle_time"), (y[None] + r.normal(0, .75 / np.sqrt(avg), (100, len(t))))[None])}, {"qubit": ["q"], "iteration": range(100), "idle_time": t})
        else:
            V = float(self.excite(mem.f01, np.array([mem.pi_amp]), mem.pi_len)[0]); sep = lambda f, a: self.snr * np.exp(-((f - self.fr - self.ro_best) / 1.5e6) ** 2) * a / self.a_opt * np.exp(1 - a / self.a_opt) * np.where(a > 10 ** ((self.punch - 10) / 20), .3, 1)      # above punch-out the states no longer separate
            def shots(a, n): s = sep(mem.ro_f, a); g = r.normal(0, 1, (4, n)); g[2] += s * (r.random(n) < V); return g
            if step == "07a": f = mem.ro_f + df; D = V * sep(f, mem.ro_amp); n = 1 / np.sqrt(avg); ds = xr.Dataset({"I_g": (("qubit", "freq"), r.normal(0, n, (1, len(f)))), "Q_g": (("qubit", "freq"), r.normal(0, n, (1, len(f)))), "I_e": (("qubit", "freq"), (D + r.normal(0, n, len(f)))[None]), "Q_e": (("qubit", "freq"), r.normal(0, n, (1, len(f))))}, {"qubit": ["q"], "freq": df}); ds = ds.assign_coords(freq_full=(("qubit", "freq"), f[None]))
            elif step == "07c":
                k = np.linspace(P["start_amp"], P["end_amp"], P["num_amps"]); a = k * mem.ro_amp; g = np.array([shots(x, P["num_runs"]) for x in a]); I = np.stack([g[:, 0], g[:, 2]], 1); Q = np.stack([g[:, 1], g[:, 3]], 1)
                ds = xr.Dataset({"I": (("qubit", "amplitude", "state", "n"), I[None]), "Q": (("qubit", "amplitude", "state", "n"), Q[None])}, {"qubit": ["q"], "amplitude": k, "readout_amp": (("qubit", "amplitude"), a[None])})
            else: g = shots(mem.ro_amp, P["num_runs"]); ds = xr.Dataset({k: (("qubit", "n"), g[i][None]) for i, k in enumerate(("I_g", "Q_g", "I_e", "Q_e"))}, {"qubit": ["q"]})
        m = M.FN[key](ds, "q", d, P, st); m["pi_len"] = mem.pi_len; self.log.append((step, P.get("num_averages"))); return m


def play(job):
    seed, kind = job; c = Chip(seed, kind); r = np.random.default_rng(seed + 10 ** 6); near = c.f01 + r.normal(0, .6e6)
    guess = {"unknown_f01": NAN, "dead": NAN, "f01_off": c.f01 + r.choice([-1, 1]) * r.uniform(3, 14) * 1e6, "two_photon": c.f01 - c.alpha / 2 + r.normal(0, .5e6), "f12": c.f01 - c.alpha + r.normal(0, .5e6), "warm": c.f01 - c.alpha + r.normal(0, .5e6), "neighbour": c.nb, "unlisted": c.nb, "known_moved": c.nb + r.uniform(-3, 3) * 1e6}.get(kind, near)
    A = c.A40 * 40 / c.L0; pi = min(.5, A * r.uniform(.7, 1.4)) if kind != "wrong_pi" else min(.9, A * r.choice([.15, .3, 3, 6]))
    mem = Memory(has_z_line=kind != "long_T1", f01=guess, drive_lo=guess + 1e8, pi_amp=pi, pi_len=c.L0, ro_f=c.fr + r.normal(0, 1e6), ro_amp=.01, ro_lo=c.fr - 1e8, others={"n": c.nb} if kind in ("neighbour", "known_moved") else {"n": NAN} if kind == "unlisted" else {}, known=kind == "known_moved", sat_amp=.5, T1=c.T1 * (r.uniform(.1, .25) if kind == "stale_T1" else r.uniform(.7, 1.4)))
    e = Engine(); t = time.time(); errs = []
    def run(*a):                   # the simulator itself must never fail, and its own limit checks must never trip
        try: return c.run(*a)
        except Exception as x: errs.append(f"{a[0]}: {x!r}"); raise
    out, d = Autopilot(e, mem, run).go(); s = mem.saved; bad = errs
    if out == "done":
        if abs(mem.f01 - c.f01) > .12e6 + c.split * 1.1e6: bad.append(f"f01 off by {(mem.f01 - c.f01) / 1e6:.2f} MHz")
        for k, v, tol in (("T1", c.T1, .15), ("T2e", c.T2e, .2), ("T2star", c.T2s, .3)):
            if k == "T2star" and c.split and any("split" in f for _, f in mem.flags): continue
            if not abs(s.get(k, NAN) / v - 1) < tol: bad.append(f"{k} {s.get(k, NAN):.1f} instead of {v:.1f}")
        if abs(float(c.excite(mem.f01, np.array([mem.pi_amp]), mem.pi_len)[0]) - 1) > .15 and not c.split: bad.append(f"pi pulse only reaches {float(c.excite(mem.f01, np.array([mem.pi_amp]), mem.pi_len)[0]):.2f}")
    if out == "done" and mem.ro_amp > 10 ** ((c.punch - 10) / 20) * 1.35: bad.append("readout above punch-out")
    if bad and kind == "unlisted" and any("neighbour" in f for _, f in mem.flags) and close_chip({"q": (out, mem), "n": ("done", Memory(f01=c.nb))})[1]: out, bad = "review", []       # caught when the chip is closed
    return dict(seed=seed, kind=kind, out=out, step=d.step, rule=d.rule, why=d.why, bad=bad, runs=len(c.log), acts=mem.actions, path=[(x[0], x[2]) for x in mem.log if x[1] != "accept"], flags=mem.flags, sec=time.time() - t)


def fuzz(n=20000):
    """Random and broken numbers: every answer must stay inside the limits, and nothing may crash."""
    e = Engine(); r = np.random.default_rng(1); from check_table import measured; L = e.lim; steps = SEQUENCE + ["search"]; keys = {s: sorted(measured(s)) for s in steps}; seen = collections.Counter(); fail = []
    for i in range(n):
        s = steps[r.integers(len(steps))]; v = lambda: float(r.choice([NAN, np.inf, -np.inf, 0, -1, 1e-9, 1e12, 10 ** r.uniform(-3, 4), r.uniform(0, 1), r.uniform(-5, 5)])); m = {k: v() for k in keys[s]}; m["params"] = {}
        if r.random() < .1: m = dict(crash=True, error=str(r.choice(["IF outside 400 MHz", "All-NaN slice", "x"])), params={})
        mem = Memory(f01=r.uniform(2.4, 5.2) * 1e9, drive_lo=r.uniform(2.4, 5.2) * 1e9, pi_amp=r.uniform(.01, .95), pi_len=float(r.choice([40, 400, 2000])), ro_f=5.5e9, ro_amp=.01, ro_lo=5.4e9, sat_amp=float(r.choice([.5, 1.0])), T1=20.0, ro_max_dbm=float(r.choice([NAN, -25, -10])), known=bool(r.random() < .5))
        try:
            d = e.decide(s, m, mem); e.remember(s, m, d, mem); seen[d.verdict] += 1
            if d.verdict in ("retry", "goto") and d.next_step not in ("search", None):
                P, no = e.prepare(d.next_step, d.node, mem)
                if not no:
                    if P.get("num_averages", 0) > L["averages"] or P.get("max_wait_time_in_ns", 0) > L["wait_ns"] + 100 or mem.pi_amp * P.get("max_amp_factor", 0) > 1 or mem.pi_len > L["pi_len_ns"] or mem.ro_amp * P.get("end_amp", 0) > e.ro_cap(mem) * 1.001 or P.get("operation_amplitude_factor", 0) * mem.sat_amp > .951 or 10 ** ((P.get("max_power_dbm", -99) - 10) / 20) > L["ro_amp"] * 1.001 or e.minutes(d.next_step, P, mem) > L["minutes_per_run"] * 1.02: fail.append((s, d.rule, P))
            if d.verdict.startswith("accept") and any(isinstance(x, float) and not math.isfinite(x) for x in d.save.values()): fail.append((s, d.rule, d.save))
        except Exception as x: fail.append((s, repr(x)))
    return seen, fail


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 90; first = int(sys.argv[2]) if len(sys.argv) > 2 else 1000; jobs = [(first + i, KINDS[i % len(KINDS)]) for i in range(N)]; T = collections.defaultdict(collections.Counter)
    with ProcessPoolExecutor(max(2, (os.cpu_count() or 4) * 2 // 3)) as ex: ff = ex.submit(fuzz); R = list(ex.map(play, jobs)); seen, fail = ff.result()
    for x in R: T[x["kind"]]["wrong" if x["bad"] else x["out"]] += 1; T[x["kind"]]["runs"] += x["runs"]
    print(f"{'case':14}{'finished right':>15}{'asked for review':>18}{'WRONG':>7}{'runs each':>11}")
    for k, c in T.items(): n = c["done"] + c["review"] + c["wrong"]; print(f"{k:14}{c['done']:15}{c['review']:18}{c['wrong']:7}{c['runs'] / n:11.1f}")
    for x in R:
        if x["bad"] or x["out"] == "review" and x["kind"] != "dead": print(x["seed"], x["kind"], x["out"], x["step"], x["rule"], "|", "; ".join(x["bad"]) or x["why"][:80], "|", " ".join(f"{a}:{b}" for a, b in x["path"])[:260])
    print(f"random input: {dict(seen)}, {len(fail)} outside limits or crashed", fail[:3])
