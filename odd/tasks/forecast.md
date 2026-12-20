# Forecast training and prediction jobs
Add Forecast to the existing application startup while preserving the current flows.
Use a modular backend and separate generated artifacts from active models.

## Specs
- S1 «tenemos alguna forma de gatillar el proceso y las epoch desde la pagina del proceso para todos los modelos, epoch y otras opciones segun la configuracion, manteniendo todo lo actual, agreguemos una pestaña de forcast con dichas funcionalidades.»
- S2 «También los modelos avanzados»
- S3 «Guardar aparte y activar manualmente (recomendado)»
- S4 «Sí, agregar Generar pronósticos»
- S5 «hagamos un backend para en el futuro quizas escalar el proceso»; «Mismo arranque, backend modular (recomendado)»

## Tasks
- T1 | S1, S5 | Modular job backend and guarded Flask API | `0062fce` + `d50eb94`; independent verification passed; native review declined for this exact candidate
- T2 | S1–S3 | Isolated legacy trainer configuration and artifacts | complete, `de90aa7`
- T3 | S1–S3 | Isolated advanced trainer configuration and artifacts | Phase3 `2a5e7d8` + `201519e`, independent verification passed; Phase5 staging `d2f899e`, independent verifier found a SQLite sidecar blocker; correction pending
- T4 | S3–S5 | Manual activation and pre-game job integration | candidate selection `df4e6df`, trainer dependency `2a43a53`, selected inference `a21a5cd`; independent integration verification pending
- T5 | S1–S5 | Forecast tab and public integration checks | UI `8d96fb5`, Flask startup `ad85065`; full suite pending

## Log
- L1 «tenemos alguna forma de gatillar el proceso y las epoch desde la pagina del proceso para todos los modelos, epoch y otras opciones segun la configuracion, manteniendo todo lo actual, agreguemos una pestaña de forcast con dichas funcionalidades. Tienes preguntas antes de comenzar?»
- L2 «También los modelos avanzados»; «Guardar aparte y activar manualmente (recomendado)»; «Sí, agregar Generar pronósticos».
- L3 «hagamos un backend para en el futuro quizas escalar el proceso»; «Mismo arranque, backend modular (recomendado)».
- L4 Baseline and Ensemble are derived predictors, not trainable checkpoints. Phase3 and Phase5 have distinct dependencies and artifact bundles; some current trainers write into shared output directories. Preserve the user's pre-existing changes to models and archive.
- L5 T1 API implementation resumed after the parent fixed the technical contract: local peer and host, exact same-origin JSON writes, single local worker and independent persistent job state. T2 legacy and both T3 advanced staging workers launched in disjoint surfaces. No task was verified at that point.
- L6 T2 RED: 11 failed, 1 passed. GREEN: 12 passed with synthetic SQLite/real legacy models; independent parent rerun: 12 passed. Phase3 writer reported 7 passing staged CLI tests, but the independent verifier required a concrete commit range or isolated candidate.
- L7 Phase3 and T1 received separate high-risk commits. T1 writer reported 20 passing isolated API tests. Both exact commit ranges were handed to independent verifiers; neither T1 nor T3 is complete. First delivery slice boundary is `2a5e7d8`; T1 is its own larger, independently reviewable backend slice.
- L8 Independent review found UTF-8 request sizing and Phase3 legacy parser abbreviations. T1 fix `d50eb94` passed 24 focused tests and 6 independent probes. Native T1 START stopped before mutation because concurrent work changed the untracked inventory; use a stable exact committed scope for a future inspection. Phase3 `201519e` restored legacy parser abbreviations `--e` and `--c`; writer tests and exhaustive parser comparison passed, independent recheck pending. The prediction adapter, Forecast UI and manual selection manifest have passing writer tests but are not integrated or verified as a feature.
- L9 T1 native review was declined without creating a lineage in the exact detached review worktree; do not retry that exact candidate. Phase3 independent recheck passed (9 tests, old abbreviations preserved, no full GPU run). Phase5 standalone staging has 23 writer tests and Phase5 runtime operations 25 passing writer tests; startup integration is in flight.
- L10 Phase5 verifier confirmed 23 staged tests and six standalone differential cases, but reproduced external `-wal`/`-shm` sidecars from a staged snapshot. The Phase5 staging and legacy/Phase3 adapters are correcting the same isolation assumption. No live database was used in the verifier.
- L11 Phase5 packaging and the per-run activation manifest were committed together as independent delivery slice `df4e6df`: writer tests 43 passed / 5 real-symlink skips for activation and 25 passed for the Phase5 operation; native and independent review outstanding. The startup worker wired the dynamic vector layout into both activation and prediction resolution.
- L12 HTTP smoke on actual Flask and a private temporary job root returned 200 for page and catalog, rejected unsafe and invalid requests, and left the queue empty. The environment reported Phase3 unavailable without CUDA-enabled PyTorch, and Phase5 unavailable without its L1 cache. Startup/page/launcher tests: 14 passed; selected inference tests: 33 passed. Trainer snapshot and runtime, UI, selected inference, and Flask startup are separate delivery slices. The prior exact `df4e6df` verifier could not import uncommitted `training.py`; commit `2a43a53` supplied it and the consolidated exact activation verification was launched.
