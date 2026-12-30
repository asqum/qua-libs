"""Apply rules.yaml to one measured run. Pure logic: no instrument, no files except the table.

  eng = Engine(); mem = Memory(...); d = eng.decide(step, numbers, mem)   ->  Decision
  Autopilot(eng, mem, run).go()                                          ->  whole sequence, `run(step, node, set)` does the measuring

Whatever the table says, `guard` has the last word: an action outside the limits becomes a review."""
import ast, functools, math, operator, re
from dataclasses import dataclass, field
from pathlib import Path
import yaml

NAN = float("nan"); SEQUENCE = ["02a", "02b", "02c", "03a", "04", "06", "above", "07a", "07c", "07b", "T1", "T2e", "T2star", "final"]
DEFAULTS = {"02a": dict(num_averages=500, frequency_span_in_mhz=10, frequency_step_in_mhz=0.05), "02c": dict(num_averages=400, frequency_span_in_mhz=15, frequency_step_in_mhz=0.1, max_power_dbm=-5, min_power_dbm=-50, num_power_points=50),
            "02b": dict(num_averages=600, min_flux_offset_in_v=-0.9, max_flux_offset_in_v=0.9, num_flux_points=91, frequency_span_in_mhz=10, frequency_step_in_mhz=0.1),
            "03a": dict(num_averages=500, operation_amplitude_factor=0.02, frequency_span_in_mhz=20, frequency_step_in_mhz=0.1), "search": dict(num_averages=1000, operation_amplitude_factor=1.0, frequency_span_in_mhz=780, frequency_step_in_mhz=1.0),
            "04": dict(num_averages=300, min_amp_factor=0.0, max_amp_factor=1.9, amp_factor_step=0.02), "06": dict(num_averages=800, min_wait_time_in_ns=16, max_wait_time_in_ns=10016, frequency_detuning_in_mhz=1.0, num_time_points=250),
            "07a": dict(num_averages=300, frequency_span_in_mhz=6, frequency_step_in_mhz=0.05), "07c": dict(num_runs=1000, start_amp=0.3, end_amp=1.95, num_amps=30, outliers_threshold=0.9), "07b": dict(num_runs=3000),
            "T1": dict(num_averages=150, histo_num=100, max_wait_time_in_ns=60016), "T2e": dict(num_averages=200, histo_num=100, max_wait_time_in_ns=40016), "T2star": dict(num_averages=500, histo_num=100, max_wait_time_in_ns=20016, frequency_detuning_in_mhz=0.5)}
# settings that never change: thermal reset, one qubit at a time, linear Ramsey axis (the nodes' own defaults differ)
_i = dict(flux_point_joint_or_independent="independent", multiplexed=False); _s = dict(flux_point_joint_or_independent_or_arbitrary="independent", reset_type="thermal", multiplexed=False, use_state_discrimination=True)
FIXED = {"02a": dict(multiplexed=False), "02b": dict(flux_point_joint_or_independent="independent"), "02c": dict(_i, max_amp=0.45), "03a": dict(_i, operation="saturation"), "search": dict(_i, operation="saturation"),
         "04": dict(_i, reset_type_thermal_or_active="thermal", state_discrimination=False), "06": dict(_i, reset_type="thermal", log_or_linear_sweep="linear", use_state_discrimination=False), "07a": _i,
         "07c": dict(_i, reset_type_thermal_or_active="thermal"), "07b": dict(_i, reset_type_thermal_or_active="thermal"), "T1": dict(_s, time_scale="log"), "T2e": dict(_s, time_scale="log"), "T2star": dict(_s, time_scale="linear")}
DEFAULTS["above"] = dict(num_averages=1000, operation_amplitude_factor=1.0, frequency_span_in_mhz=310, frequency_step_in_mhz=0.4); FIXED["above"] = FIXED["03a"]      # centred 195 MHz above f01, for this run only
DEFAULTS["final"] = dict(DEFAULTS["06"], num_time_points=300); FIXED["final"] = FIXED["06"]
SETTABLE = {"T1", "f01", "pi_amp", "pi_len", "ro_f", "ro_amp", "drive_lo", "z_offset"}
SAVEABLE = SETTABLE | {"flux_period", "dressed_f", "bare_f", "ro_max_dbm", "T2s", "F", "value"}
VERDICTS = {"accept", "accept_flag", "retry", "goto", "keep", "review", "search_next"}


@dataclass
class Memory:
    """What is known about one qubit during a run."""
    has_z_line: bool = True
    known: bool = False                       # f01 was proven on this chip before
    line_proven: bool = False
    f01: float = NAN; pi_amp: float = NAN; pi_len: float = 40; drive_lo: float = NAN; ro_f: float = NAN; ro_lo: float = NAN; ro_amp: float = NAN; z_offset: float = NAN
    ro_max_dbm: float = NAN; sat_amp: float = NAN     # last dressed readout power; amplitude of the saturation pulse at factor 1
    above_done: bool = False
    rabi_f: float = NAN; T1: float = NAN; T2e: float = NAN; T2s: float = NAN; full_scale_dbm: float = 10.0
    others: dict = field(default_factory=dict)       # neighbour -> f01
    others_ro: dict = field(default_factory=dict)    # neighbour -> resonator
    excluded: list = field(default_factory=list)     # lines shown not to be f01
    fired: dict = field(default_factory=dict); step_tries: dict = field(default_factory=dict); actions: int = 0
    ramsey: list = field(default_factory=list)       # (drive_f, offset MHz) at different drives
    windows: list = None; saved: dict = field(default_factory=dict); flags: list = field(default_factory=list); log: list = field(default_factory=list)


@dataclass
class Decision:
    verdict: str; rule: str; why: str; step: str; next_step: str = None
    node: dict = field(default_factory=dict); set: dict = field(default_factory=dict); save: dict = field(default_factory=dict)
    flag: str = None; reject_line: bool = False; line_proven: bool = False


# ---------------------------------------------------------------- safe little expression language
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
       ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.In: lambda a, b: a in b, ast.Not: operator.not_, ast.USub: operator.neg}
round4 = lambda x: int(math.ceil(x / 4 - 1e-9) * 4)
FUNCS = {"abs": abs, "min": min, "max": max, "round4": round4}


@functools.lru_cache(None)
def parse(expr): return ast.parse(expr, mode="eval")


def names(expr): return {n.id for n in ast.walk(parse(str(expr))) if isinstance(n, ast.Name)}


def evaluate(expr, env):
    if not isinstance(expr, str): return expr
    def go(n):
        if isinstance(n, ast.Expression): return go(n.body)
        if isinstance(n, ast.Constant): return n.value
        if isinstance(n, ast.Name):
            v = env[n.id]; return NAN if v is None else v
        if isinstance(n, ast.BoolOp):
            r = None
            for v in n.values:
                r = go(v)
                if bool(r) != isinstance(n.op, ast.And): return r
            return r
        if isinstance(n, ast.IfExp): return go(n.body) if go(n.test) else go(n.orelse)
        if isinstance(n, ast.UnaryOp): return OPS[type(n.op)](go(n.operand))
        if isinstance(n, ast.BinOp): return OPS[type(n.op)](go(n.left), go(n.right))
        if isinstance(n, ast.Compare):
            a = go(n.left)
            for o, c in zip(n.ops, n.comparators):
                b = go(c)
                if not OPS[type(o)](a, b): return False
                a = b
            return True
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords: return env["__f"][n.func.id](*[go(a) for a in n.args])
        raise ValueError(f"not allowed in a rule: {ast.dump(n)[:60]}")
    try: return go(parse(expr))
    except ZeroDivisionError: return NAN


ERRORS = {"if_range": r"IF.*(400|range|MHz)|intermediate frequency|max_freq <= 400e6", "all_nan": r"All-NaN slice"}


class Engine:
    def __init__(self, path=Path(__file__).with_name("rules.yaml")):
        t = yaml.safe_load(Path(path).read_text(encoding="utf-8")); self.lim = t["limits"]; self.rules = t["rules"]

    # ------------------------------------------------------------ helpers the rules may call
    def env(self, step, m, mem):
        near = lambda f, fs, w: any(abs(f - x) < w for x in fs)
        f = dict(FUNCS, excluded=lambda x: near(x, mem.excluded, 3e6), near_other_qubit=lambda x: near(x, mem.others.values(), 2e6), near_other_resonator=lambda x: near(x, mem.others_ro.values(), 1.5e6), dbm_to_amp=lambda p: 10 ** ((p - mem.full_scale_dbm) / 20),
                 ramsey_window=lambda T: round4(min(self.lim["wait_ns"] - 100, max(2000, 3.5 * T * 1000))) + 16, ramsey_detuning=lambda T: round(min(4.0, max(0.25, 7 / max(2, 3.5 * T))), 3))
        e = dict(__f=f, crash=False, error="", limit_ro_amp=self.ro_cap(mem), has_z_line=mem.has_z_line, known=mem.known or mem.line_proven, line_proven=mem.line_proven, T1=mem.T1, T2e=mem.T2e, rabi_f=mem.rabi_f, follow=NAN)
        e.update({k: v for k, v in m.items() if k != "params"})
        if step == "06" and not e["crash"]: e["follow"] = self.follow(m, mem)
        if e["crash"]: e["error"] = " ".join(k for k, r in ERRORS.items() if re.search(r, str(m.get("error", ""))))
        return e

    def ro_cap(self, mem):
        c = 10 ** ((mem.ro_max_dbm - mem.full_scale_dbm) / 20); return min(self.lim["ro_amp"], c) if math.isfinite(c) else self.lim["ro_amp"]

    def factor_cap(self, mem): return min(self.lim["drive_factor"], self.lim["drive_factor_x_amp"] / mem.sat_amp) if mem.sat_amp > 0 else NAN

    def follow(self, m, mem):
        """Move the drive by x: the fringe offset must move by -x. 1 = normal line, 2 = two-photon line."""
        for f, o in reversed(mem.ramsey):
            if 0.2e6 <= abs(m["drive_f"] - f) <= 10e6:
                r = -(m["offset"] - o) / ((m["drive_f"] - f) / 1e6)
                if abs(m.get("virtual", 0)) < 0.05:          # no set detuning: the sign is unknown, so take the reading closest to normal
                    r = min((-(s * m["offset"] - u * o) / ((m["drive_f"] - f) / 1e6) for s in (1, -1) for u in (1, -1)), key=lambda x: abs(x - 1))
                return r
        return NAN

    def windows(self):
        lo, hi = self.lim["search_ghz"]; w = self.lim["search_window_mhz"] / 1e3 * .98; n = math.ceil((hi - lo) / w); mid = [lo + (i + .5) * (hi - lo) / n for i in range(n)]
        return [round(x * 1e9) for x in sorted(mid, key=lambda x: abs(x - (lo + hi) / 2))]

    # ------------------------------------------------------------ the decision
    def decide(self, step, m, mem):
        if mem.actions >= self.lim["actions_per_qubit"]: return Decision("review", "limit-actions", f"{mem.actions} repeats used on this qubit", step)
        env = self.env(step, m, mem)
        if not env["crash"] and set(m) <= {"params", "averages"}: return Decision("review", "no-numbers", "the run gave no numbers", step)
        for r in self.rules:
            if step not in r["step"] and "any" not in r["step"]: continue
            if env["crash"] and "crash" not in names(r["when"]): continue
            if not evaluate(r["when"], env): continue
            n = mem.fired.get(r["id"], 0); do, to = r["do"], r.get("to"); spent = "tries" in r and n >= r["tries"]
            if do == "retry" and not spent and mem.step_tries.get(step, 0) >= self.lim["tries_per_step"]: return Decision("review", r["id"], f"step {step} was already repeated {mem.step_tries[step]} times", step, flag=r["why"])
            if spent:
                do = r.get("then", "review"); to = None
                if do == "search": do, to = "goto", "search"
            d = Decision(do, r["id"], r["why"] + (" (repeats used up)" if spent else ""), step, flag=r.get("flag"))
            try:
                if do in ("accept", "accept_flag") or "save" in r and do == "goto" and not spent: d.save = {k: evaluate(v, env) for k, v in r.get("save", {}).items()}
                if do in ("retry", "goto") and not spent: d.set = {k: evaluate(v, env) for k, v in r.get("set", {}).items()}; d.node = {k: evaluate(v, env) for k, v in r.get("node", {}).items()}
            except (KeyError, TypeError, ValueError, OverflowError) as e: return Decision("review", r["id"], f"rule could not be computed: {e!r}", step)
            d.line_proven = bool(r.get("line_proven")) and not spent; d.reject_line = bool(r.get("reject_line")); d.next_step = step if do == "retry" else to
            if do == "accept_flag" and not d.flag: d.flag = r["why"]
            return self.guard(d, m, mem)
        return Decision("review", "no-rule", "no rule recognises this result", step)

    # ------------------------------------------------------------ hard limits
    def guard(self, d, m, mem):
        L = self.lim; bad = []; vals = {**{k: v for k, v in d.save.items()}, **d.set}
        for k, v in {**vals, **{k: v for k, v in d.node.items() if not isinstance(v, str)}}.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v): bad.append(f"{k} is not a number")
        if bad: return Decision("review", d.rule, "; ".join(bad), d.step)
        if d.verdict == "goto" and d.next_step == "move_lo": d.set["drive_lo"] = mem.f01 + 0.1e9; d.next_step = d.step; d.verdict = "retry"
        g = lambda k: vals.get(k, getattr(mem, k, NAN))
        if "pi_len" in d.set and not 16 <= d.set["pi_len"] <= L["pi_len_ns"]: bad.append(f"pulse length {d.set['pi_len']} ns")
        if "pi_amp" in vals and not 0 < vals["pi_amp"] <= L["drive_amp"]: bad.append(f"pi amplitude {vals['pi_amp']:.3f}")
        if "ro_amp" in vals and not 0 < vals["ro_amp"] <= self.ro_cap(mem) * 1.001: bad.append(f"readout amplitude {vals['ro_amp']:.3f}")
        if "T1" in d.set and not 0.5 <= d.set["T1"] <= 500: bad.append(f"T1 of {d.set['T1']:.1f} us")
        if "z_offset" in vals and abs(vals["z_offset"]) > L["z_volt"]: bad.append(f"flux bias {vals['z_offset']:.3f} V")
        for k in ("T1", "T2e", "T2star"):
            if d.step == k and "value" in d.save and not 0 < d.save["value"] < 2000: bad.append(f"{k} of {d.save['value']} us")
        P = {**DEFAULTS.get(d.next_step or d.step, {}), **({k: v for k, v in (m.get("params") or {}).items()} if d.next_step == d.step else {}), **d.node}
        if "num_averages" in d.node: d.node["num_averages"] = P["num_averages"] = int(min(L["averages"], max(1, d.node["num_averages"])))
        if "operation_amplitude_factor" in d.node:
            f = min(P["operation_amplitude_factor"], self.factor_cap(mem)); d.node["operation_amplitude_factor"] = P["operation_amplitude_factor"] = float(f)
        for k in ("max_wait_time_in_ns",):
            if k in d.node and not 100 <= d.node[k] <= L["wait_ns"] + 100: bad.append(f"wait of {d.node[k]} ns")
        if "frequency_span_in_mhz" in d.node and P["frequency_span_in_mhz"] / P["frequency_step_in_mhz"] > L["points"]: d.node["frequency_step_in_mhz"] = P["frequency_step_in_mhz"] = P["frequency_span_in_mhz"] / L["points"]
        lo, f01 = g("drive_lo"), g("f01"); half = P.get("frequency_span_in_mhz", 0) * 5e5 if (d.next_step or d.step) in ("03a", "search") else 0
        if f01 == f01 and lo == lo and ("f01" in vals or "drive_lo" in vals or half) and abs(f01 - lo) + half > L["if_hz"]:
            lo = f01 if half > 0.3e9 else f01 + 0.1e9; d.set["drive_lo"] = lo                                  # the LO follows the qubit
            if half > L["if_hz"]: bad.append(f"scan of {2*half/1e6:.0f} MHz does not fit one LO")
        if "drive_lo" in d.set and not L["lo_ghz"][0] * 1e9 <= d.set["drive_lo"] <= L["lo_ghz"][1] * 1e9: bad.append(f"drive LO {d.set['drive_lo']/1e9:.3f} GHz")
        mins = self.minutes(d.next_step or d.step, P, mem)
        if d.verdict in ("retry", "goto") and mins > L["minutes_per_run"]:
            if "num_averages" in P: d.node["num_averages"] = max(1, int(P["num_averages"] * L["minutes_per_run"] / mins))      # fit into the time limit
            else: bad.append(f"run of {mins:.0f} minutes")
        return Decision("review", d.rule, "blocked by a hard limit: " + "; ".join(bad), d.step) if bad else d

    def minutes(self, step, P, mem):
        T1 = mem.T1 if mem.T1 == mem.T1 else 20.0; w = P.get("max_wait_time_in_ns", 0) / 1000 * {"T2e": 1.0, "06": .5, "final": .5, "T2star": .5}.get(step, .3); shot = 10 * T1 + w + 10
        n = {"06": 2 * P.get("num_time_points", 0), "final": 2 * P.get("num_time_points", 0), "T1": 94, "T2e": 94, "T2star": 150}.get(step)
        if n is None: n = P["frequency_span_in_mhz"] / P["frequency_step_in_mhz"] if step in ("03a", "search", "above") else 95 if step == "04" else 0
        return P.get("num_averages", 0) * n * (P.get("histo_num") or 1) * shot / 60e6

    def prepare(self, step, node, mem):
        """Complete settings for a run, or a reason not to run. Limits hold for the whole sweep, not only its centre."""
        L = self.lim; P = {**DEFAULTS[step], **FIXED[step]}; f = self.env(step, dict(crash=True), mem)["__f"]; no = []; num = lambda x: isinstance(x, (int, float)) and math.isfinite(x)
        if step == "T1" and num(mem.T1): P["max_wait_time_in_ns"] = round4(min(L["wait_ns"], 6e3 * mem.T1)) + 16
        if step == "T2e" and num(mem.T1): P["max_wait_time_in_ns"] = round4(min(L["wait_ns"], max(2e4, 3e3 * mem.T1))) + 16
        if step in ("T2star", "final") and num(mem.T2s): P.update(max_wait_time_in_ns=f["ramsey_window"](mem.T2s), frequency_detuning_in_mhz=f["ramsey_detuning"](mem.T2s))
        P.update({k: v for k, v in node.items() if k in P or k in ("time_scale",)})
        for k, v in P.items():
            if isinstance(v, (int, float)) and not math.isfinite(v): no.append(f"{k} is not a number")
        rf = ["ro_f", "ro_lo", "ro_amp"]; need = {"02a": rf, "02c": rf, "02b": rf, **dict.fromkeys(("search", "03a", "above"), ["f01", "drive_lo", "sat_amp"] + rf)}.get(step, ["f01", "drive_lo", "pi_amp", "pi_len", "T1"] + rf)
        no += [f"{k} is not set" for k in need if not num(getattr(mem, k))]
        if no: return P, "; ".join(no)
        if step == "04": P["max_amp_factor"] = min(P["max_amp_factor"], 0.98 / mem.pi_amp); P["amp_factor_step"] = P["max_amp_factor"] / 95
        if step == "07c":
            P["end_amp"] = min(P["end_amp"], 1.95, self.ro_cap(mem) / mem.ro_amp)                 # 2.0 would wrap to -2 on the instrument
            if P["end_amp"] <= 1.05 * P["start_amp"]: no.append("no room for a readout power sweep below the limit")
        if step == "02c": P["max_power_dbm"] = min(P["max_power_dbm"], mem.full_scale_dbm + 20 * math.log10(L["ro_amp"]))
        spec = step in ("03a", "search", "above"); centre = mem.f01; lo = mem.drive_lo; half = P.get("frequency_span_in_mhz", 0) * 5e5
        if spec: P["operation_amplitude_factor"] = min(P["operation_amplitude_factor"], self.factor_cap(mem))
        if step == "above": centre = mem.f01 + 195e6; lo = lo if abs(centre - lo) + half <= L["if_hz"] else centre; P.update(centre_hz=centre, drive_lo_hz=lo)      # the runner uses these for this run and puts f01 and LO back
        if "f01" in need and abs(centre - lo) + (half if spec else 0) > L["if_hz"]: no.append("drive outside the IF range of its LO")
        if abs(mem.ro_f - mem.ro_lo) + (P["frequency_span_in_mhz"] * 5e5 if step in ("02a", "02b", "02c", "07a") else 0) > L["if_hz"]: no.append("readout outside the IF range of its LO")
        if "pi_amp" in need and not (0 < mem.pi_amp <= L["drive_amp"] and 16 <= mem.pi_len <= L["pi_len_ns"]): no.append("pi pulse outside its limits")
        if num(mem.ro_amp) and not 0 < mem.ro_amp <= (L["ro_amp"] if step in ("02a", "02b", "02c") else self.ro_cap(mem) * 1.001): no.append("readout amplitude outside its limit")
        if step == "02b" and max(abs(P["min_flux_offset_in_v"]), abs(P["max_flux_offset_in_v"])) > L["z_volt"]: no.append("flux sweep outside its limit")
        if P.get("num_averages", 1) > L["averages"]: no.append("too many averages")
        if P.get("max_wait_time_in_ns", 0) > L["wait_ns"] + 100: no.append("wait too long")
        mins = self.minutes(step, P, mem)
        if mins > L["minutes_per_run"] and "num_averages" in P:
            if mins > 5 * L["minutes_per_run"]: no.append(f"it would take {mins:.0f} minutes")
            P["num_averages"] = max(1, int(P["num_averages"] * L["minutes_per_run"] / mins))
        return P, "; ".join(no)

    # ------------------------------------------------------------ remember the outcome
    def remember(self, step, m, d, mem):
        if step == "06" and not m.get("crash") and m.get("score", 0) >= 6 and m.get("sign_miss", 9) <= 3 * m.get("sign_tol", 0): mem.ramsey.append((m["drive_f"], m["offset"]))
        if step == "03a" and "f01" in d.save and abs(d.save["f01"] - mem.f01) > 5e6: mem.known = False      # not the line that was known
        for k, v in {**d.save, **d.set}.items():
            if k in Memory.__dataclass_fields__: setattr(mem, k, v)
        if "value" in d.save: mem.saved[step] = d.save["value"]; k = {"T1": "T1", "T2e": "T2e", "T2star": "T2s"}.get(step); setattr(mem, k, d.save["value"])
        mem.saved.update({k: v for k, v in d.save.items() if k != "value"})
        if d.flag: mem.flags.append((step, d.flag))
        if d.line_proven: mem.line_proven = True
        if step == "above" and d.verdict == "accept": mem.above_done = True
        if d.verdict == "goto" and d.next_step == "04": mem.fired.pop("rabi-not-clean", None)
        if d.verdict == "goto" and d.next_step == "06": mem.ramsey = []                       # f01 may have moved: old readings no longer compare
        if d.next_step == "search" or d.verdict == "search_next": mem.ramsey = []; mem.known = mem.line_proven = mem.above_done = False      # whatever comes next must be proven again
        if step == "04" and d.verdict.startswith("accept"): mem.rabi_f = mem.f01
        mem.log.append((step, d.verdict, d.rule, d.next_step)); mem.fired[d.rule] = mem.fired.get(d.rule, 0) + 1
        if d.verdict in ("retry", "goto", "search_next"): mem.actions += 1
        if d.verdict == "retry": mem.step_tries[step] = mem.step_tries.get(step, 0) + 1
        else: mem.step_tries[step] = 0
        if d.reject_line:                             # start afresh on another line, but never retry this one
            if mem.f01 == mem.f01: mem.excluded.append(mem.f01)
            mem.line_proven = mem.known = False; mem.ramsey = []; keep = {r["id"] for r in self.rules if r["do"] in ("goto", "search_next") or r.get("reject_line")}
            mem.fired = {k: v for k, v in mem.fired.items() if k in keep}; mem.step_tries = {}


def close_chip(results):
    """results: qubit -> (outcome, memory). Two qubits cannot share one f01: such a pair goes to review, because one was measured on the other's line."""
    k = [q for q in results if results[q][1].f01 == results[q][1].f01]; pairs = [(a, b) for i, a in enumerate(k) for b in k[i + 1:] if abs(results[a][1].f01 - results[b][1].f01) < 2e6]
    return {q: ("review" if any(q in p for p in pairs) else r[0]) for q, r in results.items()}, pairs


class Autopilot:
    """Runs the sequence. run(step, node_settings, memory) must measure and return the numbers (or {'crash': True, 'error': text})."""
    def __init__(self, engine, mem, run, sequence=SEQUENCE): self.e, self.mem, self.run, self.seq = engine, mem, run, list(sequence)

    def go(self):
        e, mem = self.e, self.mem; i, step, node = 0, self.seq[0], {}
        while True:
            if step == "03a" and mem.f01 != mem.f01: mem.windows = e.windows(); mem.f01 = mem.drive_lo = mem.windows.pop(0); step, node = "search", {}
            if step == "02b" and not mem.has_z_line: step, node = self.seq[self.seq.index("02b") + 1], {}; continue
            P, no = e.prepare(step, node, mem)
            if no: return "review", Decision("review", "limit-before-run", "not started: " + no, step)
            try: m = dict(self.run(step, P, mem) or {})
            except Exception as x: m = dict(crash=True, error=repr(x))
            m["params"] = P; m["averages"] = P.get("num_averages") or P.get("num_runs"); 
            try: d = e.decide(step, m, mem); e.remember(step, m, d, mem)
            except Exception as x: return "review", Decision("review", "internal-error", repr(x), step)
            mem.log[-1] += (m,)
            if d.verdict == "review": return "review", d
            if d.verdict == "retry": node = {**P, **d.node}; continue
            if d.verdict == "search_next" or d.next_step == "search":
                if mem.windows is None or d.next_step == "search" and not mem.windows: mem.windows = e.windows()
                if not mem.windows: return "review", Decision("review", "search-exhausted", "no line found in any window", step)
                mem.f01 = mem.drive_lo = mem.windows.pop(0); step, node = "search", {}; continue
            if d.verdict == "goto": step, node = d.next_step, dict(d.node); i = self.seq.index(step); continue
            i = self.seq.index("03a" if step == "search" else step) + 1; node = {}
            if i < len(self.seq) and self.seq[i] == "above" and (mem.known or mem.above_done): i += 1
            if i >= len(self.seq):
                if any(abs(mem.f01 - x) < 2e6 for x in mem.others.values()): return "review", Decision("review", "neighbour-line", "f01 equals another qubit's f01", step)
                if any(x != x for x in mem.others.values()): mem.flags.append(("end", "a coupled neighbour has no measured f01 yet: this could be its line. Settled by close_chip once it is measured"))
                return "done", d
            step = self.seq[i]
