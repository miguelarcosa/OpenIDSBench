# OpenIDSBench experimental freeze

Freeze version: `OpenIDSBench-v1.0-experimental-freeze`

The experimental phase is frozen. Step 13 performs no model training.

- Datasets closed: 3/3
- Predictive consistency: all true
- Step 12 cross-dataset closure: verified
- Paper manifests discovered: 7
- Referenced paper artifacts verified: 107
- Files hashed in freeze inventory: 1204
- Bytes hashed: 27788074276

## Freeze policy

- Included: scripts, result metadata/tables, paper artifacts, frozen models, audit/split/interim metadata and critical preprocessing manifests.
- Excluded from re-hashing: raw datasets and large NPY/NPZ feature or prediction matrices, except `preprocessor.npz`.
- Their provenance remains represented by previous dataset-specific audit and manifest artifacts.

STEP13_FINAL_FREEZE_OK=True
OPENIDSBENCH_EXPERIMENTAL_PHASE_CLOSED=True
