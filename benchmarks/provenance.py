"""provenance.py -- what produced a result file: the git commit of the code (and whether the tree had uncommitted
changes), the script and the environment variables of the run. Stored in every output JSON under "provenance"."""
import os, sys, subprocess, datetime


def provenance(keys=("PRODUCT", "R", "R_HI", "M_LO", "M_HI", "M_RSWITCH", "STOP_TARGET", "N_PILOT", "BUMP_M", "MODES", "EPS",
                     "REF_JSON", "REF_GREEK", "NO_OPTION_A", "S_FRACS", "CASES", "GRID", "BUDGET", "TARGET", "XI", "NSTEP", "OUT")):
    here = os.path.dirname(os.path.abspath(__file__))
    def git(*a):
        try:
            return subprocess.run(["git", "-C", here] + list(a), capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return ""
    return dict(commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain", "--untracked-files=no")),
                script=os.path.basename(sys.argv[0]),
                env={k: (os.path.basename(os.environ[k]) if "/" in os.environ[k] else os.environ[k]) for k in keys if k in os.environ},
                date=datetime.datetime.now().isoformat(timespec="seconds"))
