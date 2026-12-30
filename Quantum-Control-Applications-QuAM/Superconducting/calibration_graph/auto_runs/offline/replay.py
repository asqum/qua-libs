"""Replay every saved run through the rules and compare with answer_key.json. python replay.py [tuning|other|all] [-v]
tuning = the q1-q6 statistics runs the thresholds were set on. other = all other campaigns: thresholds were not fitted to them, but some rules were
written because of events in them, so this is NOT a blind test.
The saved data cannot show what a changed setting would have given; simulate.py covers that part."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import collections, json, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from decide import *
import measure as M

ROOT = Path(__file__).resolve().parents[3]; HERE = Path(__file__).parent
F01 = {"q1": 3.3151e9, "q2": 3.3646e9, "q3": 3.4190e9, "q4": 3.0484e9, "q5": 4.1059e9, "q6": 2.8324e9}
DRESSED = {"q1": 5.5468e9, "q2": 5.6799e9, "q3": 5.6346e9, "q4": 5.5949e9, "q5": 5.5035e9}
RES = {**DRESSED, "q5bare": 5.4986e9, "q6": 4.8282e9}
ALIAS = {"T1one": "T1", "T2eone": "T2e"}


def one(rel):
    try: return rel, M.measure(ROOT / rel), None
    except Exception as e: return rel, [], repr(e)


def judge(e, rel, step, q, m, hist):
    """hist holds the runs of this qubit just before this one, as a live run would know them."""
    s = "search" if step == "03a" and m["span"] > 300e6 else ALIAS.get(step, step)
    mem = Memory(has_z_line=q not in ("q5", "q6"), T1=hist.get("T1", nan := float("nan")), T2e=hist.get("T2e", nan), others={k: v for k, v in F01.items() if k != q}, others_ro={k: v for k, v in RES.items() if k[:2] != q}); mem.ramsey = list(hist.get("ramsey", []))
    f = m.get("f01_after"); mem.f01 = m.get("drive_f") or f or nan; mem.pi_len = m.get("pi_len") or 40; mem.drive_lo = m.get("f01_lo") or nan
    d = e.decide(s, m, mem); e.remember(s, m, d, mem); hist["ramsey"] = mem.ramsey[-3:]
    if s in ("T1", "T2e") and d.verdict.startswith("accept"): hist[s] = d.save["value"]
    return s, d


def accepted(k, d):
    """Accepting is right when only the node's own fit was bad and our reading of the same data is good."""
    if d.verdict not in ("accept", "accept_flag"): return False
    if k["cause"] == "bad_fit_good_data" and k["verdict"] == "faulty" and "f01" in d.save: return abs(d.save["f01"] - F01[k["qubits"][0]]) > 1.5e6
    if k["cause"] == "bad_fit_good_data" and k["verdict"] == "faulty" and "dressed_f" in d.save: return not abs(d.save["dressed_f"] - DRESSED.get(k["qubits"][0], 0)) < 1e6
    return True


T1REF = {"q1": (9, 12.5), "q2": (9, 13), "q3": (8.5, 16), "q4": (12, 17), "q5": (11, 15), "q6": (19, 29)}      # us, over all campaigns


def wrong_value(q, s, d):
    """Accepted is not enough: the stored number must be the known one. Checked for f01, dressed resonator and T1."""
    if "f01" in d.save and not (F01[q] - 1.5e6 < d.save["f01"] < F01[q] + (4e6 if q == "q5" else 1.5e6)): return f"f01 {d.save['f01'] / 1e9:.4f}"      # q5 moves up to 4 MHz with q4's bias
    if "dressed_f" in d.save and q in DRESSED and k_recent(d.save["dressed_f"], q) > 1.5e6: return f"dressed {d.save['dressed_f'] / 1e9:.4f}"
    if s == "T1" and not T1REF[q][0] < d.save["value"] < T1REF[q][1]: return f"T1 {d.save['value']:.1f}"


def k_recent(f, q): return 0 if abs(f - DRESSED[q]) > .3e9 else abs(f - DRESSED[q])      # another chip's resonator is not comparable


def chains(rows):
    """What a live run would have done: once a step on a line is refused, nothing after it on that line is reached."""
    out = collections.Counter()
    for k, s, q, d, m in rows:
        if k["cause"] == "wrong_line" and k["verdict"] == "faulty" and d.verdict.startswith("accept"): out["Ramsey passed a wrong line" if s == "06" else "reached only after Ramsey" if s in ("07a", "07c", "07b", "T1", "T2e", "T2star") else "before Ramsey, not yet proven"] += 1
    return dict(out)


def main(which="all", verbose=False):
    key = {k["folder"]: k for k in json.loads((HERE / "answer_key.json").read_text(encoding="utf-8"))}; e = Engine(); rows = []; hist = {}; skipped = 0
    order = sorted(key, key=lambda f: ((ROOT / f / "data.json").stat().st_mtime, f))
    with ProcessPoolExecutor(6) as ex: R = list(ex.map(one, order, chunksize=4))
    for rel, L, err in R:
        k = key[rel]
        for step, q, m in L:
            if len(L) > 1: continue            # runs on several qubits carry one label for all of them
            if k["evidence"].startswith("f02/2 scan") or step == "03a" and abs(m["centre"] - F01.get(q, 0)) > 60e6 and m["span"] < 300e6 and k["verdict"] == "good": skipped += 1; continue      # f02/2 scans are not f01 steps
            s, d = judge(e, rel, step, q, m, hist.setdefault((rel.split("/")[0], q), {})); rows.append((k, s, q, d, m))
    use = [r for r in rows if which == "all" or r[0]["set"] == which]
    for name in dict.fromkeys(r[0]["set"] for r in use):
        T = collections.defaultdict(collections.Counter); bad = []
        for k, s, q, d, m in use:
            if k["set"] != name or k["verdict"] == "unclear": continue
            took = accepted(k, d); off = wrong_value(q, s, d) if took and k["verdict"] == "good" else None
            if off: bad.append(f"{k['folder']}: {off}")
            T[s][("good" if k["verdict"] == "good" else "faulty", took)] += 1
        print(f"\n== {name} runs\n{'step':8}{'good':>6}{'accepted':>10}{'faulty':>8}{'caught':>8}{'let through':>13}"); tot = collections.Counter()
        for s in SEQUENCE + ["search"]:
            c = T.get(s)
            if c: g, b = c[("good", True)] + c[("good", False)], c[("faulty", True)] + c[("faulty", False)]; print(f"{s:8}{g:6}{c[('good', True)]:10}{b:8}{c[('faulty', False)]:8}{c[('faulty', True)]:13}"); tot.update(c)
        g, b = tot[("good", True)] + tot[("good", False)], tot[("faulty", True)] + tot[("faulty", False)]; print(f"{'all':8}{g:6}{tot[('good', True)]:10}{b:8}{tot[('faulty', False)]:8}{tot[('faulty', True)]:13}")
        print("good runs accepted with a wrong value:", bad or "none")
        print("wrong-line runs that look fine on their own:", chains([r for r in use if r[0]["set"] == name]) or "none")
    print(f"\n{skipped} f02/2 scans left out")
    if verbose:
        for k, s, q, d, m in use:
            took = accepted(k, d); mark = "let through" if took and k["verdict"] == "faulty" else "refused good" if not took and k["verdict"] == "good" else ""
            if mark: print(f"{mark:13}{k['set'][:3]} {k['folder'].split('/')[0][5:12]} {os.path.basename(k['folder'])[:26]:27}{q} {d.rule:22}{d.verdict:8} key: {k['cause']} [{k['confidence'][0]}] {k['evidence'][:110]}")
    return rows


if __name__ == "__main__": main(next((a for a in sys.argv[1:] if not a.startswith("-")), "all"), "-v" in sys.argv)
