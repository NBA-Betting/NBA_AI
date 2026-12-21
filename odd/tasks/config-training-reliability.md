# Config training reliability
Diagnose failures from the actual saved Config jobs without editing the active database or model artifacts.
Follow-up to `odd/tasks/config-module.md`.

## Specs
- S1 «Training data is unavailable or cannot be snapshotted safely.»
- S2 «Linear · 392e582f · Error» «Training process failed (exit 1). investiga la causa raiz y solucionalo»

## Tasks
- T1 | S1 | Reproduce and repair readiness against the running application's SQLite access | `1840e6e` (formerly `4ef1862`); 18 passed, 1 Windows symlink skip; independent WAL consistency probe passed
- T2 | S2 | Identify the failing split, enable a usable split, and surface actionable training errors | reproduced; `1e33720` (formerly `20ca4c7`); empty-split guard, validation control, and legacy WAL backup; successful Linear training on private real-data copy
- T3 | S1–S2 | Verify against disposable fixtures and separately against an isolated copy of the user's data | real-data and consolidated Edge suite passed (332 tests, 6 symlink skips); independent concurrent SQLite backup probe passed on the exact candidate

## Log
- L1 «corrige los siguientes errores: 2026-12-20 16:33:09 - src.forecast_jobs.service - ERROR - Forecast operation failed (run f99da223836547e3858ad83fbd3a4ccc)
Traceback (most recent call last):
  File "C:\Users\mauri\OneDrive\Documentos\NBA_AI\src\forecast_jobs\service.py", line 275, in _run
    operation.run(JobContext(self, run_id, root), operation.validate(json.loads(row['params'])))
  File "C:\Users\mauri\OneDrive\Documentos\NBA_AI\src\config_runtime\model_workflow.py", line 213, in run
    summary = data_readiness(source, **params)
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "C:\Users\mauri\OneDrive\Documentos\NBA_AI\src\config_runtime\model_workflow.py", line 189, in data_readiness
    raise RuntimeError('Training data is unavailable or cannot be snapshotted safely.') from None 

respecto a los modelos: Linear · 392e582f · Error
operation_failed

Running staged training.
Training process failed (exit 1). investiga la causa raiz y solucionalo»
- L2 Private job metadata: Linear used cutoff `2026-03-31`, validation `2025-2026`. The failed preparation used cutoff `2026-12-20`. A quiet copy of the configured DB checked with the Linear parameters: 0 training rows and 1,121 validation rows. No active database/model writes.
- L3 Isolated exact CLI run used the reported Linear split and exited `1` in RidgeCV with `Found array with 0 sample(s) (shape=(0, 43))`. The database contains only `2025-2026` and `2026-2027`; with cutoff `2026-12-20` and validation `2026-2027`, the viable chronological split is 1,321 training rows and 355 validation rows. Snapshot failure is separate: it cannot be inferred from empty split counts or the later sidecar-free sample. A disposable live-WAL regression will isolate that failure mode.
- L4 Config template RED reproduced the missing validation-season control. The UI now submits and gates on the same cutoff and validation season, preserves the choices on reload, and explains empty training or validation cohorts. First browser attempt could not import the expired disposable Playwright install; a fresh scratch install restored the runner and 6 Config/Edge tests passed.
- L5 Disposable database with a held WAL writer reproduced the original readiness error. Readiness now observes a single native read-only transaction, sees only committed rows, lists eligible seasons, and logs phase/error code without local paths. It cannot retrospectively recover what caused the original f99 execution.
- L6 Staged verification on a private copy failed at a distinct WAL guard instead of reaching the new split message. Isolated SQLite confirmed that a read-only connection to a quiet WAL-mode DB can leave an empty WAL and an SHM file; Edge reproduced the follow-on trainer rejection after Prepare data. T2 is adding a bounded SQLite backup path for legacy training, preserving the conservative path for other trainers. No production database or artifacts were written.
- L7 Independent T1 verification: 18 passed with one Windows symlink skip; detached old baseline reproduced S1. The new read kept both queries on the same snapshot even with a commit in between, and the subsequent read saw the commit. Readiness did not modify DB/WAL bytes in the live-writer fixture.
- L8 `20ca4c7` uses SQLite online backup for valid existing legacy WAL/SHM pairs with a ten-second deadline and path checks; no writes to source DB/WAL pages. Other trainers and quiescent raw-copy behavior retain strict rejection. The staged worker now translates empty split failures into safe actionable messages. Focused CLI and job handler checks: 69 passed, 1 deselected pending the complete suite.
- L9 On an isolated 1.94 GB copy, readiness followed by the real staged Ridge worker rejected the old split with `Training partition is empty. Change the cutoff date or validation season, or add historical games.` The same path trained successfully at cutoff `2026-12-20`, validation `2026-2027`: 1,321 train, 355 validation, 60.85% win accuracy and 9.797 points average score MAE. Source DB/WAL size and timestamps on the copy were unchanged, and staged artifacts were temporary. Real user data/model artifacts remained untouched.
- L10 Consolidated suite exited 0: 332 passed, six skipped (Windows symbolic-link permissions). Included the Edge WAL regression and the previously deselected all-model default CLI test. A differential check compared `--help` and a valid Ridge `--dry-run` against the prior code with a complete two-season fixture: identical stdout, stderr, exit status, and no artifacts. Native assessment requires review for concurrent SQLite access; exact T1 and T2 inspections both returned partial forecast (step 1, execute, `fresh_target_ready`); no new lineage started with the existing reviewer routing blocker.
- L11 The independent verifier for T2 exhausted its quota without a verdict. Kept the passing 332-test suite and real-data copy result. History was subsequently rewritten to drop the oversized archive; the mapped runtime, UI, trainer, and test paths have no diff from `20ca4c7` to the current branch. A new bounded independent attempt requires restored availability and explicit approval; no automatic retry. The ambient native review scope is the accumulated branch, not this fix.
- L12 User confirmed restored quota and authorized one targeted recovery on the original exact candidate. The verifier recovered prior evidence: 74 passed, one deselected, clean diff, and an isolated JS probe showing cutoff and season each invalidate readiness and enter both request payloads. The previous WAL probe failed in fixture initialization before exercising the application. The corrected concurrent-backup probe passed on the exact candidate. The baseline rejected a valid active WAL, and the corrected path pinned all 320 original rows across three backup steps while another connection committed a replacement and spilled 20 uncommitted rows. The source DB hash stayed unchanged; the WAL hash matched the writer's post-write state. No production data was used.
