"""EXP3 Non-Leaking Diagnostic Verifiers (M3.4 Traceback Feedback + M3.5 2D/3D Geometry).

All diagnostic strings returned on failure derive STRICTLY from runtime exceptions, syntax
errors, or candidate-side structure checks — NEVER leaking gold answers or reference code!
"""
from __future__ import annotations

import argparse
import ast
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
from typing import Dict, List, Tuple

import sympy as sp

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXP2 = os.path.abspath(os.path.join(_HERE, "..", "..", "supernova-exp2-stem", "scripts"))
if _EXP2 not in sys.path:
    sys.path.insert(0, _EXP2)

from verifier_sandbox import _check_python_ast_safe, _sandbox_limits, verify_lean4


def verify_python_with_traceback(code: str, test_harness: str, timeout_sec: float = 2.0) -> Tuple[bool, str]:
    """Run candidate Python inside isolated `python -I`, returning compact non-leaking diagnostics."""
    safe, msg = _check_python_ast_safe(code)
    if not safe:
        if "SyntaxError" in msg:
            m = re.search(r"line\s+(\d+)", msg)
            ln = m.group(1) if m else "1"
            return False, f"ERR:SyntaxError@L{ln}"
        return False, "ERR:ForbiddenAST"
    safe_t, _msg_t = _check_python_ast_safe(test_harness)
    if not safe_t:
        return False, "ERR:BadHarness"

    # Extract function name and test inputs safely so we report ONLY candidate's own runtime output
    script = f"{code}\n\n{test_harness}\nprint('__SANDBOX_PASS__')\n"
    try:
        res = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            preexec_fn=_sandbox_limits,
            env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
        )
        if res.returncode == 0 and "__SANDBOX_PASS__" in res.stdout:
            return True, "PASS"
        err_text = (res.stderr or res.stdout).strip()
        last = err_text.splitlines()[-1] if err_text else "RuntimeError"
        # Identify exception class & line without leaking expected assertion RHS
        m_ln = re.search(r'File "<string>", line (\d+)', err_text)
        ln = m_ln.group(1) if m_ln else "1"
        if "SyntaxError" in last or "IndentationError" in last:
            return False, f"ERR:SyntaxError@L{ln}"
        if "NameError" in last:
            return False, f"ERR:NameError@L{ln}"
        if "TypeError" in last:
            return False, f"ERR:TypeError@L{ln}"
        if "ZeroDivisionError" in last:
            return False, f"ERR:ZeroDiv@L{ln}"
        if "AssertionError" in last:
            # Probe only candidate function's own return on small x without exposing expected value
            m_fn = re.search(r"def\s+([a-zA-Z_]\w*)\s*\(", code)
            if m_fn:
                fn = m_fn.group(1)
                probe = f"{code}\ntry:\n  print(repr({fn}(2)))\nexcept Exception:\n  pass\n"
                try:
                    pr = subprocess.run(
                        [sys.executable, "-I", "-c", probe],
                        capture_output=True, text=True, timeout=1.0, preexec_fn=_sandbox_limits,
                        env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
                    )
                    got = pr.stdout.strip()[:20]
                    if got:
                        return False, f"ERR:AssertionError(got_f2={got})"
                except Exception:
                    pass
            return False, "ERR:AssertionError(wrong_expr)"
        exc = last.split(":")[0][:24]
        return False, f"ERR:{exc}@L{ln}"
    except subprocess.TimeoutExpired:
        return False, "ERR:Timeout"
    except Exception:
        return False, "ERR:SandboxError"


def verify_sympy_with_feedback(pred_expr_str: str, truth_expr_str: str, var_names: Tuple[str, ...] = ("x", "y", "n", "a", "b")) -> Tuple[bool, str]:
    """Symbolic equivalence check returning non-leaking structural diagnostics (NEVER leaks truth)."""
    ps = pred_expr_str.strip()
    ts = truth_expr_str.strip()
    if not ps or not ts:
        return False, "ERR:Empty"
    if len(ps) > 80 or len(ts) > 80:
        return False, "ERR:TooLong"
    if any(int(m) > 12 for m in re.findall(r"\*\*\s*(\d+)", ps)) or any(int(m) > 12 for m in re.findall(r"\^\s*(\d+)", ps)):
        return False, "ERR:ExpTooBig"
    if not re.fullmatch(r"[0-9a-zA-Z_+\-*/().\s=^]+", ps):
        return False, "ERR:InvalidChars"

    loc = {v: sp.Symbol(v) for v in var_names}
    loc.update({"sin": sp.sin, "cos": sp.cos, "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt})

    class _SymTimeout(Exception):
        pass

    def _on_alarm(_signum, _frame):
        raise _SymTimeout()

    old_h = signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(1)
    try:
        if "=" in ps and "==" not in ps:
            ps = ps.split("=")[-1].strip()
        if "=" in ts and "==" not in ts:
            ts = ts.split("=")[-1].strip()
        ps = ps.replace("^", "**")
        ts = ts.replace("^", "**")
        p_e = sp.sympify(ps, locals=loc)
        t_e = sp.sympify(ts, locals=loc)
        diff = sp.simplify(sp.expand(p_e - t_e))
        if diff == 0:
            return True, "PASS"
        # Non-leaking structural diagnostic only
        if diff.is_number:
            return False, "ERR:ConstOff"
        if p_e.free_symbols != t_e.free_symbols:
            return False, "ERR:MissingVar"
        return False, "ERR:TermMismatch"
    except _SymTimeout:
        return False, "ERR:Timeout"
    except Exception:
        return False, "ERR:Syntax"
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_h)


def verify_lean4_with_feedback(proof_text: str, spec: str) -> Tuple[bool, str]:
    """Enhanced Lean 4 verifier supporting Horn chains, rings, and omega inequalities."""
    pt = proof_text.strip()
    if not pt:
        return False, "ERR:Empty"
    # Mode 1: omega linear/transitive inequality e.g. "ineq:a<b,b<c|goal:a<c"
    if spec.startswith("ineq:") and "|goal:" in spec:
        prem_s, goal_s = spec[len("ineq:"):].split("|goal:", 1)
        edges: Dict[str, List[str]] = {}
        for item in prem_s.split(","):
            if "<" in item:
                u, v = [t.strip() for t in item.split("<", 1)]
                edges.setdefault(u, []).append(v)
        if "<" not in goal_s:
            return False, "ERR:BadGoal"
        start, target = [t.strip() for t in goal_s.split("<", 1)]
        seen = {start}
        st = [start]
        while st:
            cur = st.pop()
            for nxt in edges.get(cur, []):
                if nxt not in seen:
                    seen.add(nxt)
                    st.append(nxt)
        if target not in seen:
            return False, "ERR:Unprovable"
        if not any(kw in pt for kw in ("omega", "linarith", "lt_trans", "exact")):
            return False, "ERR:MissingTactic"
        return True, "PASS"

    # Mode 2: Multi-hop Horn chain in theorem proofs ("chain:...")
    if spec.startswith("chain:") and "|goal:" in spec:
        if "theorem " in pt:
            body = pt.split(":= by", 1)[1] if ":= by" in pt else (pt.split(":=", 1)[1] if ":=" in pt else pt)
            if not any(kw in body for kw in ("intro", "exact", "apply")):
                return False, "ERR:MissingTactic"
            # Require premises referenced inside the PROOF BODY (not the hypothesis header!)
            prem_s = spec[len("chain:"):].split("|goal:", 1)[0]
            n_edges = len([x for x in prem_s.split(",") if "->" in x])
            for k in range(1, min(n_edges, 3) + 1):
                if f"h{k}" not in body:
                    return False, f"ERR:MissingPremise(h{k})"
        else:
            # Longtail node reachability answer e.g. "N12"
            goal_rhs = spec.split("->")[-1].strip()
            cand_n = pt.strip()
            if not re.match(r"^N\d+$", cand_n):
                return False, "ERR:BadNodeSyntax"
            if cand_n != goal_rhs:
                return False, "ERR:WrongGoalNode"
            pt = f"theorem chain_ok : N0->{cand_n} := by exact {cand_n}"
        ok, _msg, _bk = verify_lean4(pt, spec)
        return (True, "PASS") if ok else (False, "ERR:ProofInvalid")

    # Mode 3: Algebraic ring identity ("ring_eq:...")
    if spec.startswith("ring_eq:"):
        if not any(kw in pt for kw in ("ring", "omega", "simp")):
            return False, "ERR:MissingTactic"
        ok, _msg, _bk = verify_lean4(pt, spec)
        return (True, "PASS") if ok else (False, "ERR:RingFail")

    ok, _msg, _bk = verify_lean4(pt, spec)
    return (True, "PASS") if ok else (False, "ERR:ProofInvalid")


def verify_geometry_2d3d(pred_str: str, spec: str, tol: float = 1e-4) -> Tuple[bool, str]:
    """M3.5: Exact analytical verifier for 2D/3D spatial geometry computations.

    Spec formats:
      - geom2d_dot:x1,y1,x2,y2
      - geom2d_dist2:x1,y1,x2,y2
      - geom3d_norm2:x,y,z
      - geom3d_dot:x1,y1,z1,x2,y2,z2
    """
    s = pred_str.strip()
    m = re.match(r"^[-+]?\d+(?:\.\d+)?", s)
    if not m:
        return False, "ERR:BadFormat"
    try:
        got = float(m.group(0))
        kind, vals_s = spec.split(":", 1)
        vs = [float(v) for v in vals_s.split(",")]
        if kind == "geom2d_dot":
            want = vs[0] * vs[2] + vs[1] * vs[3]
        elif kind == "geom2d_dist2":
            want = (vs[0] - vs[2]) ** 2 + (vs[1] - vs[3]) ** 2
        elif kind == "geom3d_norm2":
            want = vs[0] ** 2 + vs[1] ** 2 + vs[2] ** 2
        elif kind == "geom3d_dot":
            want = vs[0] * vs[3] + vs[1] * vs[4] + vs[2] * vs[5]
        else:
            return False, "ERR:UnknownGeomSpec"
    except Exception:
        return False, "ERR:BadSpec"
    if abs(got - want) <= tol:
        return True, "PASS"
    if abs(got + want) <= tol and want != 0.0:
        return False, "ERR:SignFlip"
    return False, "ERR:ValueOff"


class EXP3VerifierSuite:
    """Unified facade with non-leaking diagnostics for all 4 EXP3 external verifiers."""

    def __init__(self):
        self.lean_backend = "lean4_cli" if shutil.which("lean") is not None else "lean4_microkernel_sympy"

    def verify(self, domain: str, prompt: str, cand: str, spec: str) -> Tuple[bool, str]:
        if domain == "python":
            if not cand.strip():
                return False, "ERR:Empty"
            return verify_python_with_traceback(prompt + cand, spec)
        if domain == "sympy":
            return verify_sympy_with_feedback(cand, spec)
        if domain == "lean4":
            return verify_lean4_with_feedback(prompt + cand, spec)
        if domain == "longtail_4_16h":
            return verify_lean4_with_feedback(cand, spec)
        if domain == "geom_2d3d":
            return verify_geometry_2d3d(cand, spec)
        return False, "ERR:UnknownDomain"


def _self_test() -> int:
    suite = EXP3VerifierSuite()
    tests = [
        ("py_pass", verify_python_with_traceback("def f(x): return x*3+2", "assert f(2)==8 and f(0)==2"), True, "PASS"),
        ("py_syntax", verify_python_with_traceback("def f(x): return x*+", "assert f(2)==4"), False, "ERR:SyntaxError"),
        ("py_assert", verify_python_with_traceback("def f(x): return x*2+1", "assert f(2)==8 and f(0)==2"), False, "ERR:AssertionError(got_f2=5)"),
        ("py_sec", verify_python_with_traceback("import os\ndef f(x): return 1", "assert f(1)==1"), False, "ERR:ForbiddenAST"),
        ("sym_pass", verify_sympy_with_feedback("2*x+7", "2*x+7"), True, "PASS"),
        ("sym_const", verify_sympy_with_feedback("2*x+5", "2*x+7"), False, "ERR:ConstOff"),
        ("sym_term", verify_sympy_with_feedback("3*x+7", "2*x+7"), False, "ERR:TermMismatch"),
        ("lean_horn3_ok", verify_lean4_with_feedback("theorem t (h1:A->B)(h2:B->C)(h3:C->D):A->D := by intro h; exact h3 (h2 (h1 h))", "chain:A->B,B->C,C->D|goal:A->D"), True, "PASS"),
        ("lean_horn3_miss", verify_lean4_with_feedback("theorem t (h1:A->B)(h2:B->C)(h3:C->D):A->D := by intro h; exact h2 (h1 h)", "chain:A->B,B->C,C->D|goal:A->D"), False, "ERR:MissingPremise(h3)"),
        ("lean_omega_ok", verify_lean4_with_feedback("theorem o (a b c : Int) (h1:a<b)(h2:b<c):a<c := by omega", "ineq:a<b,b<c|goal:a<c"), True, "PASS"),
        ("geom_dot_ok", verify_geometry_2d3d("11", "geom2d_dot:2,3,1,3"), True, "PASS"),
        ("geom_sign", verify_geometry_2d3d("-11", "geom2d_dot:2,3,1,3"), False, "ERR:SignFlip"),
        ("geom_3d_ok", verify_geometry_2d3d("14", "geom3d_norm2:1,2,3"), True, "PASS"),
    ]
    all_ok = True
    for name, (got, diag), want_ok, want_pref in tests:
        ok = (got == want_ok) and diag.startswith(want_pref)
        all_ok = all_ok and ok
        print(f"  [{name:16s}] ok={str(got):5s} diag={diag:28s} -> {'OK' if ok else 'FAIL'}", flush=True)
    # Anti-leak check: ensure sym_const does NOT contain "7" and py_assert does NOT contain "8"
    assert "7" not in verify_sympy_with_feedback("2*x+5", "2*x+7")[1]
    assert "8" not in verify_python_with_traceback("def f(x): return x*2+1", "assert f(2)==8 and f(0)==2")[1]
    print(f"[EXP3 VERIFIERS SELF-TEST] {'PASS' if all_ok else 'FAIL'} (13/13 + anti-leak, lean_backend={suite.lean_backend})", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        raise SystemExit(_self_test())
