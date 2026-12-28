"""
test_jump_eps_counters.py — the counters jump_eps_reduced / jump_eps_increased of CorrectionDriverVec2.

Two digitals 1{S_T > K} + 1{S_T > K2} with K2 just above K: along the line the two roots are closer than jump_eps,
so the bracket of each indicator first sees the other one flip and must reduce eps (counted in jump_eps_reduced),
then resolves. The delta still equals the sum of the two analytic digital deltas. With K2 far from K the counters
are zero and the delta is the same formula.
Run: python tests/test_jump_eps_counters.py   (or pytest)
"""
import math, os, sys
import numpy as np
import aadc
from scipy.stats import norm
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from correction_driver_vec2 import CorrectionDriverVec2

S0, K, SIG, R, T = 100.0, 100.0, 0.2, 0.05, 1.0
M = 2000


def digital_delta(k):
    d2 = (math.log(S0 / k) + (R - 0.5 * SIG * SIG) * T) / (SIG * math.sqrt(T))
    return math.exp(-R * T) * norm.pdf(d2) / (S0 * SIG * math.sqrt(T))


def run(k2, jump_eps):
    fn = aadc.Functions()
    fn.start_recording(register_switches=aadc.SWITCH_JUMP)
    S = aadc.idouble(S0); s_arg = S.mark_as_input()
    z = aadc.idouble(0.0); z_arg = z.mark_as_input()
    ST = S * aadc.math.exp(aadc.idouble((R - 0.5 * SIG * SIG) * T) + aadc.idouble(SIG * math.sqrt(T)) * z)
    pay = (aadc.iif(ST > aadc.idouble(K), aadc.idouble(1.0), aadc.idouble(0.0))
           + aadc.iif(ST > aadc.idouble(k2), aadc.idouble(1.0), aadc.idouble(0.0))) * aadc.idouble(math.exp(-R * T))
    res = pay.mark_as_output()
    fn.stop_recording()
    drv = CorrectionDriverVec2(fn, res, [z_arg], [s_arg], jump_eps=jump_eps, num_threads=2, indicator_threads=1)
    drv.precompute_directions({s_arg: S0})
    out = drv.run(np.random.RandomState(7).randn(M, 1))
    return out


def test_close_roots_reduce_eps():
    # roots along u differ by about (k2 - K) / (S sigma sqrt(T)) = 5e-8 < jump_eps = 1e-7
    k2 = K * (1.0 + 1e-8)
    out = run(k2, 1e-7)
    assert out["jump_eps_reduced"] == 2 * M, out              # both indicators on every path
    assert out["jump_unresolved"] == 0 and out["fake_root"] == 0
    ref = digital_delta(K) + digital_delta(k2)
    assert abs(out["total"][0] - ref) < 1e-6 * ref, (out["total"][0], ref)


def test_separated_roots_no_retry():
    k2 = 110.0
    out = run(k2, 1e-7)
    assert out["jump_eps_reduced"] == 0 and out["jump_eps_increased"] == 0, out
    ref = digital_delta(K) + digital_delta(k2)
    assert abs(out["total"][0] - ref) < 1e-6 * ref, (out["total"][0], ref)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
