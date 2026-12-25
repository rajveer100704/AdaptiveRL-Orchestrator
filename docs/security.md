# Dependency security

Audits, all in `.github/workflows/security.yml` with pinned tool versions so a run can be reproduced:

* `dependency-audit`: `uvx "pip-audit==2.10.1"` over `uv export --frozen --all-groups` (runtime and
  dev, exactly the locked registry versions). It cannot evaluate URL requirements, so it **skips**
  the Git-pinned Pillow, and it skips `torch+cpu` (not on PyPI).
* `installed-environment-audit`: `uv sync --frozen --all-groups`, then pip-audit over the installed
  `site-packages` with the OSV service and `--strict`, followed by a coverage check that fails
  unless every installed package was evaluated and Pillow was evaluated at its locked version.
* `bandit`: `uvx "bandit==1.9.4"` at medium or higher severity.

## Pillow CVE-2026-137940: temporary Git pin (2026-12-23)

**Advisory.** GHSA-rr9w-vmjp-9cg9 / CVE-2026-137940 (medium; published 2026-12-22): ImageMath
integer divide and modulo check only for a zero divisor, so `INT32_MIN / -1` and `INT32_MIN % -1`
overflow and crash the process with SIGFPE. Mode-`I` images with `INT32_MIN` can come from a
crafted TIFF. Affected: every Pillow release `<= 13.0.0`. Patched release: **none yet**. PyPI's
latest release is still 13.0.0 (checked 2026-12-23). This project reaches Pillow only through
matplotlib (PNG output of locally generated figures) and never calls ImageMath, so practical
exposure is low, but the locked version was vulnerable and the audit correctly failed.

**Fix used.** Pillow is declared directly and pinned in `[tool.uv.sources]` to the upstream fix
commit `f1d7ae17507a9131ee5f7599dd045a6ef4d40e08` ("Avoid overflow in ImageMath I mode division and
modulo by -1", python-pillow/Pillow#10641, merged 2026-11-27, GitHub-verified signature, an
ancestor of Pillow `main`). It changes `DIV_I`/`MOD_I` in `src/_imagingmath.c` and adds
`test_binary_int32_min`. At that commit Pillow reports **13.1.0.dev0** and requires Python
**>= 3.11**. It is a development snapshot, not a release, and is built from source.

**Consequences, stated plainly.**

* **Python 3.10 support is removed** (`requires-python = ">=3.11"`, CI matrix now 3.11, 3.12,
  3.13). The fix commit does not support 3.10, and the last 3.10-compatible release (12.3.0) is
  affected with no fixed 12.x release. Removing the 3.10 fork from `uv.lock` dropped only
  3.10-specific entries; every version locked for Python >= 3.11 is unchanged apart from Pillow.
* **Pillow is compiled on install.** It needs a C compiler, `git`, and zlib and libjpeg headers.
  CI installs `libjpeg-dev zlib1g-dev` (Ubuntu runners have the compiler and git); both
  Dockerfiles install `build-essential git libjpeg-dev zlib1g-dev` for the build and purge them in
  the same layer, keeping the `libjpeg62-turbo` runtime library.
* **Windows: `uv sync` fails out of the box.** With MSVC Build Tools installed, the build stops at
  `RequiredDependencyException: zlib` because Windows has no zlib/libjpeg headers (checked
  2026-12-23). Windows users need those libraries (Pillow's `winbuild/build_prepare.py`), or WSL
  or Docker, until a released Pillow with wheels replaces the pin.

**Verification (2026-12-23).** In WSL Ubuntu 24.04, Pillow was built from the pinned commit for
Python 3.11.15, 3.12.3 and 3.13.12 (JPEG disabled locally only because libjpeg headers were not
installed there; this does not affect ImageMath). On each: installed version 13.1.0.dev0 with
`direct_url.json` recording the pinned commit; the upstream ImageMath tests from that source tree
passed (53, including `test_binary_int32_min`); `tests/test_pillow_security.py` passed. Negative
control: the released 13.0.0 wheel crashes the same snippet with SIGFPE (exit 136), and both
project tests fail on it. Audit behaviour, checked with pip-audit 2.10.1:

| audit | result |
|---|---|
| registry export (`dependency-audit`) | exit 0, but Pillow **skipped** ("URL requirements cannot be pinned"); not evidence about Pillow |
| installed environment, OSV, `--path <venv>/lib/python3.11/site-packages` | Pillow evaluated at 13.1.0.dev0: 0 known vulnerabilities |
| same command on an environment with Pillow 13.0.0 | exit 1: CVE-2026-137940 |
| same command with `--path <venv>` (the venv root) | **scans 0 packages and still reports "No known vulnerabilities found"**; the coverage check fails this case |

OSV evaluates development versions against the advisory range: a direct OSV query returns the
advisory for 13.0.0 and nothing for 13.1.0.dev0.

**Torch.** The registry audit still skips `torch 2.13.0+cpu` (not on PyPI). A direct OSV query
for `torch 2.13.0+cpu` returns no advisories, and OSV does carry torch advisories (2.11.0 returns
one). The `installed-environment-audit` job prints whether pip-audit evaluated or skipped torch;
see its log for the authoritative status.

**Release transition.** The pin is temporary. Pillow's release issue
(python-pillow/Pillow#10276) targets 13.1.0 for 2027-01-02, which is not guaranteed. When a
release is published: confirm on PyPI that it is a tag containing `f1d7ae17`, that the advisory
lists it as patched, and that wheels exist for the supported Pythons; then remove the
`[tool.uv.sources]` Pillow entry, require `pillow>=<that release>`, run `uv lock`, drop the native
build steps from CI and the Dockerfiles if no longer needed, and rerun both audits and the tests.
Restoring Python 3.10 support would additionally need a fixed 12.x release.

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

## Resolution: torch 2.13.0 (runtime checked on Windows; Linux CI passes)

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
| runtime compatibility (import, test suite, determinism under torch 2.13) | **verified on Windows only**: 145 passed, 0 skipped, 0 failed (includes the determinism and SB3-vs-NumPy tests). Linux CI (GitHub Actions, ubuntu-latest, torch 2.13.0+cpu) passes the full suite on Python 3.11 and 3.13 (264 tests on 2026-12-25) |
| SB3 inference / checkpoint compatibility (loading the 3 original and 5 candidate checkpoints with SB3 2.8.0 on torch 2.13; NumPy-vs-SB3 equality) | **verified on Windows only** for the 7 checkpoints with a matching environment (actions identical to torch 2.11); `ppo_v1` deserializes only (no environment) |
| experiment results under torch 2.13 | **not reproduced**: every reported result was produced with torch 2.11.0+cpu; nothing was re-run or retrained under torch 2.13 |

Status: **security findings resolved in the lock file; runtime and checkpoint compatibility verified
on Windows; test suite passing in Linux CI; experiment reproduction and the Docker/live stack not
verified.** The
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
