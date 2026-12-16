# Dependency security

Audits: `uvx "pip-audit==2.10.1"` over `uv export --frozen --all-groups` (runtime and dev, exactly
the locked versions), and `uvx "bandit==1.9.4"` at medium or higher severity. Both run in
`.github/workflows/security.yml`; the tool versions are pinned so a run can be reproduced.

## setuptools advisories (Phase 1 open finding)

| advisory | affected | fixed in | what it is |
|---|---|---|---|
| PYSEC-2026-3447 / CVE-2026-59890 / GHSA-h35f-9h28-mq5c | setuptools < 83.0.0 | 83.0.0 | `sdist` builds apply `MANIFEST.in` exclusions without Unicode normalisation; on macOS APFS/HFS+ an NFD file name can bypass an NFC exclusion and be packed into a source distribution |
| GHSA-xmj3-9gf7-h52w | setuptools < 84.1.0 | 84.1.0 | Windows only: the legacy `Wheel.install_as_egg` path joins a wheel's `namespace_packages.txt` entry to the egg directory, so a drive-qualified path creates an empty `__init__.py` outside it (attacker picks the location, not the content) |

**Dependency path.** setuptools is not a direct dependency. It enters only through torch:
`stable-baselines3 → torch 2.11.0(+cpu) → setuptools<82` (torch's own metadata pins it below 82).
uv therefore resolved setuptools 81.0.0, and no compatible fixed version existed while torch stayed
on 2.11.

**Exposure.** Neither code path runs in this project: nothing builds an sdist (the project is not
packaged for distribution), and nothing calls `setuptools.wheel.Wheel.install_as_egg` (installs
use uv and pip wheels). torch imports setuptools only for its C++ extension builder, which the
project does not use. The finding was real but not exploitable here.

**Second finding, hidden by the audit.** pip-audit cannot audit the `torch==2.11.0+cpu` wheel (a local
version, not on PyPI) and silently *skips* it. Auditing `torch==2.11.0` directly reports
**PYSEC-2025-194 / CVE-2025-3000 / GHSA-rrmf-rvhw-rf47** (memory corruption in `torch.jit.script`,
local attack vector; fixed in 2.13.0). The project never calls `torch.jit` (0 matches across all
packages and tests), so it is not reachable here either. Because of this skip, a clean pip-audit
run does **not** by itself cover torch: audit the matching PyPI version separately.

## Proposed resolution: torch 2.13.0 (UNVALIDATED at runtime)

torch's published metadata (PyPI JSON API, checked 2026-12-14): 2.12.0 still requires
`setuptools<82`; 2.13.0 and later require `setuptools>=77.0.3`. The lock was changed with
`uv lock --upgrade-package torch==2.13.0 --upgrade-package setuptools`. The package-name set is
identical before and after (110 packages; lock names diffed).

| check (2026-12-16) | command | result |
|---|---|---|
| lock consistent with pyproject | `uv lock --check` | exit 0 |
| audit, new lock (runtime + dev) | `uvx "pip-audit==2.10.1" -r <uv export --frozen --all-groups> --no-deps --disable-pip` | exit 0, "No known vulnerabilities found" (torch+cpu skipped) |
| audit, torch 2.13.0 directly | same, `torch==2.13.0` | "No known vulnerabilities found" |
| audit, old lock | same, pre-upgrade lock | exit 1 (setuptools 81.0.0: 2 advisories) |
| audit, torch 2.11.0 directly | same, `torch==2.11.0` | PYSEC-2025-194 |
| wheels for the CI matrix | lock inspection | `torch-2.13.0+cpu` cp310, cp311, cp312 manylinux x86_64 present |
| **runtime compatibility** (SB3 2.8.0 load of all 8 checkpoints, NumPy-vs-SB3 inference equality, test suite, determinism) | not run | **NOT VERIFIED**: installing torch 2.13 needs ~1-1.5 GB; the system drive had 2.4 GB free and the host was under memory pressure, so no install was attempted. The project `.venv` still runs torch 2.11.0+cpu / setuptools 81.0.0, and every Phase 2 test and experiment ran on that. |

### What the `uv.lock` diff contains

`git diff --numstat uv.lock` reports 1513 insertions / 522 deletions, but it compares against
**HEAD (the last commit, before Phase 1)**, so it mixes two separate changes:

| change | lines | content | runtime-tested? |
|---|---|---|---|
| Phase 1 (HEAD -> pre-upgrade lock, committed in the Phase 1 dependency commit) | +1507 / -518 | CPU-only torch index (removes 21 CUDA/NVIDIA/triton packages), dev tools added (ruff, mypy, pytest-cov, coverage, pyyaml, types-pyyaml, ...), routine upgrades (fastapi 0.136 -> 0.16x, starlette 1.0 -> 1.x, opentelemetry 1.41 -> 1.46, urllib3, certifi, pillow, ...) | **yes**: the project `.venv` matches this lock exactly (91 of 91 applicable pins, checked with `importlib.metadata`), and the full test suite ran on it |
| torch upgrade (pre-upgrade lock -> current `uv.lock`, a separate final commit) | +46 / -44 | exactly three package entries replaced: `setuptools` 81.0.0 -> 84.2.1, `torch` 2.11.0 -> 2.13.0, `torch` 2.11.0+cpu -> 2.13.0+cpu; the only other edits are the torch references inside the dependency lists of `adaptive-ai-orchestrator` and `stable-baselines3` | **no** |

No other package version, source, marker, `requires-python` or resolution marker changed in the
torch upgrade (structured comparison of both lock files with `tomllib`). The current lock differs
from the installed `.venv` in exactly two pins: torch and setuptools.

### Status, separated

| aspect | status |
|---|---|
| advisory and lock-file resolution | **resolved in the lock**: setuptools 84.2.1 is above both fixed versions (83.0.0, 84.1.0); torch 2.13.0 is the fixed version for PYSEC-2025-194 / CVE-2025-3000 / GHSA-rrmf-rvhw-rf47 (one advisory, three IDs); `uv lock --check` passes |
| pip-audit findings | new lock: no known vulnerabilities **among the packages pip-audit could audit**; `torch==2.13.0+cpu` is skipped ("not found on PyPI"), so torch was audited separately as `torch==2.13.0` (clean). A pip-audit pass on the lock is **not** a torch result. |
| runtime compatibility (import, test suite, determinism under torch 2.13) | **not verified**: torch 2.13 was never installed |
| SB3 inference / checkpoint compatibility (loading the 3 original and 5 candidate checkpoints with SB3 2.8.0 on torch 2.13; NumPy-vs-SB3 equality) | **not verified**: never run under torch 2.13 |

Status: **security findings resolved in the lock file only; runtime and checkpoint compatibility
unverified.** The
upgrade is kept in its own commit, after the Phase 1 dependency commit, so it can be reviewed or
reverted on its own. The pre-upgrade lock (torch 2.11.0 / setuptools 81.0.0, the versions every test
and experiment in this repository ran on) is preserved in Git history as the `uv.lock` of the Phase 1
dependency commit. To find and read it:

```bash
git log --oneline -- uv.lock                          # lists the commits that changed uv.lock
git show <phase-1-dependency-commit>:uv.lock          # the pre-upgrade lock (torch 2.11.0)
```

Reverting the torch upgrade commit restores that lock.

To validate when resources allow (isolated, does not touch `.venv`):

```bash
uv venv /tmp/v213 --python 3.11
uv export --frozen --all-groups --no-hashes --no-emit-project -o /tmp/req.txt
uv pip install --python /tmp/v213 --torch-backend cpu -r /tmp/req.txt
/tmp/v213/bin/python -m pytest -q          # includes SB3 vs NumPy inference equality and determinism tests
```
