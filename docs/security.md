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

## Resolution: torch 2.13.0 (runtime checked on Windows only; Linux CI not yet run)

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
| **runtime compatibility, Windows** | separate temporary environment from `uv sync --frozen` (see below) | **passed**: Windows, Python 3.11.0, torch 2.13.0+cpu, setuptools 84.2.1, SB3 2.8.0, gymnasium 1.2.3, NumPy 2.4.4. 145 tests passed, 0 skipped, 0 failed; Ruff passed; mypy passed (15 files); `uv lock --check` passed. The install used about 0.6 GB. The project `.venv` was not changed and still runs torch 2.11.0+cpu / setuptools 81.0.0 |
| **checkpoint compatibility, Windows** | SB3 2.8.0 `PPO.load` on CPU, 300 deterministic predictions per checkpoint in its matching environment, same observations replayed under torch 2.11 | **passed**: all 8 archives load. The 7 with a matching environment (`ppo_v2`, `ppo_capacity_v1`, five candidates): spaces match, actions valid, probabilities finite, actions identical to torch 2.11 and to the NumPy re-implementation, max probability difference 2.4e-07 (float32 level). `ppo_v1` deserializes but has no matching environment, so it is **not** validated as a policy. No checkpoint was modified or re-saved |
| audit, installed torch 2.13 environment | `uvx "pip-audit==2.10.1" -r <uv pip freeze of that environment> --no-deps --disable-pip` | "No known vulnerabilities found"; `torch 2.13.0+cpu` **skipped** (not on PyPI). The PyPI equivalents `torch==2.13.0` and `setuptools==84.2.1` were audited separately: clean. The CPU wheel itself was not audited |
| **not covered** | | Linux / Ubuntu CI (not yet run), re-running any experiment under torch 2.13, training under torch 2.13, Docker/live stack |

### What the `uv.lock` diff contains

`git diff --numstat uv.lock` reports 1513 insertions / 522 deletions, but it compares against
**HEAD (the last commit, before Phase 1)**, so it mixes two separate changes:

| change | lines | content | runtime-tested? |
|---|---|---|---|
| Phase 1 (HEAD -> pre-upgrade lock, committed in the Phase 1 dependency commit) | +1507 / -518 | CPU-only torch index (removes 21 CUDA/NVIDIA/triton packages), dev tools added (ruff, mypy, pytest-cov, coverage, pyyaml, types-pyyaml, ...), routine upgrades (fastapi 0.136 -> 0.16x, starlette 1.0 -> 1.x, opentelemetry 1.41 -> 1.46, urllib3, certifi, pillow, ...) | **yes**: the project `.venv` matches this lock exactly (91 of 91 applicable pins, checked with `importlib.metadata`), and the full test suite ran on it |
| torch upgrade (pre-upgrade lock -> current `uv.lock`, a separate final commit) | +46 / -44 | exactly three package entries replaced: `setuptools` 81.0.0 -> 84.2.1, `torch` 2.11.0 -> 2.13.0, `torch` 2.11.0+cpu -> 2.13.0+cpu; the only other edits are the torch references inside the dependency lists of `adaptive-ai-orchestrator` and `stable-baselines3` | **Windows only**: test suite and checkpoint compatibility passed in a separate environment (2026-12-16); no experiment re-run; Linux not tested |

No other package version, source, marker, `requires-python` or resolution marker changed in the
torch upgrade (structured comparison of both lock files with `tomllib`). The current lock differs
from the installed `.venv` in exactly two pins: torch and setuptools.

### Status, separated

| aspect | status |
|---|---|
| advisory and lock-file resolution | **resolved in the lock**: setuptools 84.2.1 is above both fixed versions (83.0.0, 84.1.0); torch 2.13.0 is the fixed version for PYSEC-2025-194 / CVE-2025-3000 / GHSA-rrmf-rvhw-rf47 (one advisory, three IDs); `uv lock --check` passes |
| pip-audit findings | new lock and the installed torch 2.13 environment: no known vulnerabilities **among the packages pip-audit could audit**; `torch==2.13.0+cpu` is skipped ("not found on PyPI"), so torch was audited separately as `torch==2.13.0` (clean) and `setuptools==84.2.1` likewise (clean). A pip-audit pass is **not** a result for the CPU wheel itself, which pip-audit cannot audit. |
| runtime compatibility (import, test suite, determinism under torch 2.13) | **verified on Windows only**: 145 passed, 0 skipped, 0 failed (includes the determinism and SB3-vs-NumPy tests). Linux CI has not run |
| SB3 inference / checkpoint compatibility (loading the 3 original and 5 candidate checkpoints with SB3 2.8.0 on torch 2.13; NumPy-vs-SB3 equality) | **verified on Windows only** for the 7 checkpoints with a matching environment (actions identical to torch 2.11); `ppo_v1` deserializes only (no environment) |
| experiment results under torch 2.13 | **not reproduced**: every reported result was produced with torch 2.11.0+cpu; nothing was re-run or retrained under torch 2.13 |

Status: **security findings resolved in the lock file; runtime and checkpoint compatibility verified
on Windows only; Linux CI, experiment reproduction and the Docker/live stack not verified.** The
upgrade is kept in its own commit, after the Phase 1 dependency commit, so it can be reviewed or
reverted on its own. The pre-upgrade lock (torch 2.11.0 / setuptools 81.0.0, the versions every test
and experiment in this repository ran on) is preserved in Git history as the `uv.lock` of the Phase 1
dependency commit. To find and read it:

```bash
git log --oneline -- uv.lock                          # lists the commits that changed uv.lock
git show <phase-1-dependency-commit>:uv.lock          # the pre-upgrade lock (torch 2.11.0)
```

Reverting the torch upgrade commit restores that lock.

How the Windows check was run (separate environment; `uv.lock`, `pyproject.toml` and `.venv` unchanged):

```bash
UV_PROJECT_ENVIRONMENT=<tmp>/v213 UV_LINK_MODE=hardlink uv sync --frozen --all-groups --no-install-project --python 3.11
<tmp>/v213/Scripts/python -m pytest -q -p no:cacheprovider -W default::DeprecationWarning -W default::UserWarning
<tmp>/v213/Scripts/ruff check --no-cache .
<tmp>/v213/Scripts/mypy --no-incremental
uv lock --check
uv pip freeze --python <tmp>/v213/Scripts/python > freeze.txt
uvx "pip-audit==2.10.1" -r freeze.txt --no-deps --disable-pip          # torch+cpu is skipped; audit torch==2.13.0 separately
```

The checkpoint comparison used an ad-hoc probe that is not part of the repository: load each
checkpoint with `PPO.load(path, device="cpu")`, roll its environment for 300 deterministic
predictions, save the observations, replay them under torch 2.11 (`.venv`), and compare actions and
action probabilities. On Linux, the same `uv sync --frozen` and test commands are what CI runs.
