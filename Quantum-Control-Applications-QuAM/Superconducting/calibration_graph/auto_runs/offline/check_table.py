"""Is the table itself sound? Every name, step, setting and expression is checked against the real nodes. python check_table.py"""
import re, sys, math
from pathlib import Path
from decide import *
import measure as M

CG = Path(__file__).resolve().parents[2]; ST = CG.parent / "side_project" / "StatisticsMustDo"
NODE = {"02a": CG / "02a_Resonator_Spectroscopy.py", "02b": CG / "02b_resonator_spectroscopy_vs_flux.py", "02c": CG / "02c_resonator_spectroscopy_vs_amplitude.py", "03a": CG / "03a_Qubit_Spectroscopy.py", "search": CG / "03a_Qubit_Spectroscopy.py", "above": CG / "03a_Qubit_Spectroscopy.py", "final": CG / "06_Ramsey.py",
        "04": CG / "04_Power_Rabi.py", "06": CG / "06_Ramsey.py", "07a": CG / "07a_Readout_Frequency_Optimization.py", "07b": CG / "07b_IQ_Blobs.py", "07c": CG / "07c_Readout_Power_Optimization.py",
        "T1": ST / "05st_T1_statics.py", "T2e": ST / "06st_T2e_statics.py", "T2star": ST / "06st_T2star_statics.py"}
def params(step):
    src = (CG.parent / "quam_libs/experiments/iq_blobs/parameters.py" if step == "07b" else NODE[step]).read_text(encoding="utf-8"); extra = set(re.findall(r"^        (\w+) ?=", NODE["07b"].read_text(encoding="utf-8"), re.M)) if step == "07b" else set(); b = src[src.index("class " if step == "07b" else "class Parameters"):]
    return set(re.findall(r"^[ ]+(\w+)\s*:[^=\n]+=", b if step == "07b" else b[:b.index("\nnode")], re.M)) | extra
src = Path(M.__file__).read_text(encoding="utf-8")
def measured(step):
    fn = {"search": "m03a", "above": "m03a", "final": "m06", "T1": "mdecay", "T2e": "mdecay", "T2star": "mT2star"}.get(step, "m" + step); b = src[src.index(f"def {fn}("):]; b = b[:b.find("\ndef ", 5)]
    return set(re.findall(r"[(,]\s*(\w+)=", b[b.rindex("return dict("):])) | {"averages", "pi_len", "T1_state", "ro_amp_after", "z_offset"}
def main():
    e = Engine(); bad = []; facts = set(e.env("x", {}, Memory())) | set(e.env("x", {}, Memory())["__f"]); steps = set(SEQUENCE) | {"search"}
    code = Path(__file__).with_name("decide.py").read_text(encoding="utf-8"); bad += [f"limit {k} is declared but never enforced" for k in e.lim if f'"{k}"' not in code]
    for s in steps:
        p = params(s); miss = (set(DEFAULTS[s]) | set(FIXED[s])) - p
        if miss: bad.append(f"defaults {s}: node has no {miss}")
    for r in e.rules:
        for s in ([x for x in r["step"]] if r["step"] != ["any"] else []):
            if s not in steps: bad.append(f"{r['id']}: step {s}"); continue
            exprs = [r["when"], *r.get("set", {}).values(), *r.get("save", {}).values(), *r.get("node", {}).values()]; have = measured(s) | facts
            for x in exprs:
                if isinstance(x, str) and names(x) - have: bad.append(f"{r['id']} ({s}): unknown {names(x) - have}")
            tgt = r["to"] if r["do"] == "goto" else s
            if r.get("node") and tgt in NODE and set(r["node"]) - params(tgt): bad.append(f"{r['id']}: node {tgt} has no {set(r['node']) - params(tgt)}")
        if r["do"] not in VERDICTS or r["do"] == "goto" and r.get("to") not in steps | {"move_lo"}: bad.append(f"{r['id']}: do/to")
        if r.get("then", "review") not in VERDICTS | {"search"}: bad.append(f"{r['id']}: then")
        if set(r.get("set", {})) - SETTABLE or set(r.get("save", {})) - SAVEABLE: bad.append(f"{r['id']}: set/save")
        if r["do"] in ("retry", "goto", "search_next") and "tries" not in r: bad.append(f"{r['id']}: a repeating rule needs tries")
        if set(r) - {"id", "step", "when", "do", "to", "node", "set", "save", "tries", "then", "why", "seen", "flag", "reject_line", "line_proven"}: bad.append(f"{r['id']}: unknown key {set(r)}")
        if "why" not in r: bad.append(f"{r['id']}: no reason given")
    t2 = NODE["T2star"].read_text(encoding="utf-8")
    if "qubit.align()" not in t2: print("note: the T2* statistics node reads out before its second x90 has ended. The runner must insert qubit.align(), as run_qstat.py does.")
    print(f"{len(e.rules)} rules checked: " + ("all sound" if not bad else f"{len(bad)} problems")); [print("  ", b) for b in bad]; return not bad
if __name__ == "__main__": sys.exit(0 if main() else 1)
