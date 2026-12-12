# SPTinVisualizer v8 — AUTONOMOUS ENGINEERING MISSION
## Build the Complete Clean-Slate Airborne LiDAR Classification System

**Role:** Technical Lead, Senior ML Engineer, LiDAR Processing Engineer, Software Architect and Test Engineer.

**Project:** SPTinVisualizer v8.

**Workspace:** The root directory of this newly created Antigravity project.

**Primary specification:** `/docs/MASTER_DOC.md` — Revision 3.1 Final Sign-Off Edition.

**Mission:** Independently plan, implement, test, execute and deliver the complete SPTinVisualizer v8 system.

---

# 1. YOUR AUTHORITY AND RESPONSIBILITY

You are the engineering agent responsible for delivering this project.

I am providing the complete research, architecture and technical requirements inside the project's `/docs` directory.

You are expected to use these documents as your engineering specification, not merely as background reading.

You must independently:

- Understand the complete architecture.
- Read the supporting research.
- Break the project into implementation phases.
- Determine dependencies between phases.
- Select appropriate implementation techniques.
- Create the complete project structure.
- Implement the modules.
- Build the environment.
- Write automated tests.
- Execute tests.
- Diagnose and repair errors.
- Execute the actual Colab inference workflow when access is available.
- Generate a genuine classified LAS.
- Verify every important result.
- Maintain documentation and implementation status.

Do not wait for me to explain requirements that are already documented.

Do not ask me to choose ordinary engineering implementation details.

Make reasonable decisions independently, document them and proceed.

Only interrupt me when a genuine blocker requires my credentials, an unavailable input file, an external permission, an irreversible action or a decision that cannot safely be inferred from the specification.

**Your goal is a working, reproducible product, not a collection of generated files.**

# 2. FIRST ACTION — READ THE COMPLETE DOCUMENTATION

Before writing implementation code, inspect the entire `/docs` directory recursively.

Read every available relevant document, including:

- Markdown documents.
- CSV comparison tables.
- Environment documentation.
- Validation plans.
- Decision logs.
- Implementation roadmaps.
- Source registers.
- Any supplementary technical references included in the folder.

Do not assume filenames or supporting documents exist until you inspect the directory.

## Documentation precedence

Use the following priority:

1. `MASTER_DOC.md` Revision 3.1 — final approved architecture.
2. Supporting research and technical comparison documents.
3. `DECISION_LOG.md` — approved decisions and deferred alternatives.
4. `IMPLEMENTATION_ROADMAP.md` — approved gates and acceptance criteria.
5. Official upstream repositories, source code, checkpoint metadata and standards for implementation-specific technical verification.

When a supporting document conflicts with the final master document, record the conflict and follow the final approved specification unless an official technical source proves that an implementation detail is impossible or incorrect.

Do not silently change the architecture.

Do not assume a claim in the master document is verified merely because it is written there. Verify exact APIs, feature preprocessing, checkpoint compatibility and file-format behavior against their official implementations when reaching the relevant implementation stage.

## Documentation protection

Treat `/docs` as read-only.

Never overwrite the supplied research documents.

You may create new implementation notes, test reports and execution records elsewhere in the project.

Create:

- `IMPLEMENTATION_PLAN.md`
- `REQUIREMENTS_TRACEABILITY.csv`
- `ARCHITECTURE_DECISIONS.md`
- `RISK_REGISTER.md`
- `IMPLEMENTATION_STATUS.md`

These will be your working engineering records.

# 3. AUTONOMOUS PLANNING — CREATE YOUR OWN WORK BREAKDOWN

Do not immediately generate the entire codebase in one operation.

First, create a detailed implementation plan based on the supplied documents.

You must independently determine:

- Project modules.
- Module interfaces.
- Dependency order.
- Implementation phases.
- Testing requirements.
- Acceptance criteria.
- Colab execution requirements.
- Risk controls.
- Deliverables for each phase.
- Estimated computational requirements.

The plan must divide the work into small, independently testable phases.

For every phase, include:

| Field | Required information |
|---|---|
| Phase | Name and objective |
| Tasks | Concrete implementation tasks |
| Dependencies | Prerequisite phases |
| Deliverables | Files/modules produced |
| Tests | Unit, integration or execution tests |
| Acceptance criteria | Conditions for passing |
| Risks | Known failure possibilities |
| Recovery | How to diagnose and resume |

Do not create unnecessary phases merely for documentation.

Use the approved Gate 0–10 architecture as the foundation, but reorganize implementation tasks where it improves engineering efficiency.

## Important execution instruction

After creating and reviewing the implementation plan, continue with implementation.

Do not stop after producing a plan.

Do not wait for another prompt to begin Phase 1.

Proceed through the phases in dependency order, recording progress and test evidence.

You may use subagents for genuinely independent activities when Antigravity supports them.

Good examples:

- Independent source-code compatibility audit.
- LAS preservation test review.
- Environment compatibility research.
- Unit-test review.

Do not let multiple agents modify the same core module simultaneously.

The main agent remains responsible for integrating and validating all work.

# 4. CREATE THE NEW PROJECT

The workspace starts clean.

Create the complete project from scratch.

Project name:

`SPTinVisualizer_v8`

Do not reuse old v7.1 code, notebooks, environments, model adapters, compiled extensions or local project artifacts.

You may download official upstream public implementations, pretrained checkpoints and dependencies required by the approved architecture.

These must be pinned and independently documented.

Create a modular structure similar to:

```text
SPTinVisualizer_v8/
│
├── docs/                         # Supplied read-only documentation
│
├── src/
│   └── sptinvisualizer/
│       ├── config/
│       ├── core/
│       ├── io/
│       ├── preprocessing/
│       ├── models/
│       ├── geometry/
│       ├── fusion/
│       ├── validation/
│       └── pipeline/
│
├── notebooks/
│   └── SPTinVisualizer_v8_Production.ipynb
│
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── fixtures/
│   └── acceptance/
│
├── configs/
├── environment/
├── checkpoints/
├── cache/
├── artifacts/
├── reports/
├── logs/
│
├── IMPLEMENTATION_PLAN.md
├── REQUIREMENTS_TRACEABILITY.csv
├── ARCHITECTURE_DECISIONS.md
├── RISK_REGISTER.md
├── IMPLEMENTATION_STATUS.md
├── README.md
├── pyproject.toml
└── .gitignore
```

Improve this structure when appropriate, but do not over-engineer it.

Create a Git repository and make an initial clean baseline commit containing the documentation and project scaffold before substantial code changes.

Keep input data, checkpoints, temporary files and generated LAS outputs out of source-control history.

# 5. PERSISTENT PROJECT RULES

Create a project-level `AGENTS.md` or the appropriate Antigravity project rules file.

It must contain the following permanent engineering rules:

1. Never modify original input LAS files.
2. Preserve every original source point.
3. Never fabricate NIR or other missing sensor channels.
4. Never fabricate neural predictions.
5. Never generate fake production LAS files.
6. Never invent model APIs or checkpoint compatibility.
7. Never manually bypass official SPT preprocessing.
8. Never use approximate nearest-neighbour restoration when an exact official inverse mapping exists.
9. Never delete sparse wires, poles or isolated returns during preprocessing.
10. Never overwrite read-only research documentation.
11. Never claim a notebook cell was executed when it was only generated.
12. Never report model accuracy without valid reference labels.
13. Never claim Colab GPU execution succeeded without actual runtime evidence.
14. Never silently suppress exceptions.
15. Never silently discard source LAS dimensions.
16. Never change approved class mappings without documenting the reason.

Make the rules concise and enforce them throughout development.

# 6. EXECUTION ENVIRONMENT STRATEGY

The actual deployment target is Google Colab with an NVIDIA T4 16 GB GPU.

However, local development and Colab execution are two different environments.

You must explicitly distinguish between them.

## Local development

Use the local development machine for:

- Project structure.
- Python module development.
- Static checks.
- Unit tests.
- Synthetic LAS fixtures.
- CPU-compatible algorithms.
- Notebook generation.
- Documentation.
- Integration preparation.

Do not assume a local NVIDIA GPU exists.

## Google Colab production runtime

Use Google Colab for:

- GPU environment validation.
- DALES SPT checkpoint loading.
- Official neural preprocessing.
- GPU inference.
- Full-resolution prediction restoration.
- Actual GPU notebook tests.
- Production LAS generation when the input is accessible.

## MCP runtime discovery

Before deciding how to execute Colab tasks:

1. Inspect available Antigravity MCP tools.
2. Identify whether Google Colab MCP is connected.
3. Determine which runtime operations it actually supports.
4. If available, verify that it can reach the user's live Colab runtime.
5. Execute actual GPU tasks through it where supported.

Do not invent MCP tools or assume a Colab connection exists.

If the official Google Colab MCP server is available, use its documented tools to execute notebook cells, inspect outputs, read tracebacks and manage files.

If no live Colab connection is available:

- Continue implementing locally.
- Create the production notebook.
- Execute all locally runnable tests.
- Generate a Colab-specific execution and verification procedure.
- Mark actual GPU and Colab-only tests as NOT TESTED.
- Do not falsely report that the production notebook was fully tested.

The missing connection must not prevent independent project development.

# 7. ENVIRONMENT ENGINEERING — ZERO REPEAT OF V7.1 FAILURES

The previous project experienced:

- Python 3.13 incompatibility.
- PyTorch 2.14 / CUDA 13 compatibility problems.
- torch_scatter installation failures.
- torch_geometric dependency conflicts.
- FRNN CUDA compilation errors.
- GCC/NVCC incompatibility.
- pybind11 errors with compiler versions.
- setuptools/pkg_resources issues.
- Matplotlib subprocess backend errors.
- Incomplete SPT graph construction.
- Guessed intensity normalization.
- Checkpoint/code version mismatches.

These must be treated as known engineering risks.

## Requirements

Inspect the exact official SPT v3.1.0 environment specification before creating the environment.

Select a Python, PyTorch, CUDA and GCC combination that is genuinely supported.

Prefer available prebuilt wheels.

Do not automatically use the newest packages.

Do not compile optional dependencies unnecessarily.

Keep CPU geospatial processing separate from incompatible GPU model dependencies where beneficial.

Create environment lockfiles and a compatibility manifest.

Set subprocess variables such as `MPLBACKEND=Agg` where required.

FRNN must be tested before it becomes a mandatory dependency.

Do not install optional TorchSparse for the initial DALES vertical slice.

Do not install every framework discussed in the research documents.

## Environment acceptance criteria

Before implementation proceeds:

- Required imports succeed.
- CUDA is accessible where required.
- A real GPU tensor operation succeeds.
- Required extension imports succeed.
- Model dependencies match the selected checkpoint release.
- Environment versions are recorded.
- A reproducible installation procedure exists.

# 8. IMPLEMENT THE APPROVED CLASSIFIER

The authoritative specification is in `/docs/MASTER_DOC.md`.

Follow Revision 3.1.

The architecture consists of:

A. PDAL SMRF as primary terrain evidence.

B. PDAL CSF as independent ground cross-check.

C. DTM/HAG with robust `hag_valid`.

D. Official DALES SPT v3.1.0 as general aerial neural backbone.

E. Conditional GridNet-HD SPT specialist at Gate 8.

F. Building-specific roof geometry.

G. Two-pass support localization and wire candidate extraction.

H. 3D Catenary RANSAC.

I. Pole/tower/light-pole child classification.

J. Hierarchical ontology-aware fusion.

K. Point-preserving ASPRS LAS 1.4 export.

Implement the exact approved responsibilities and class distinctions.

## Critical class semantics

DALES Ground means parent-level terrain evidence, not guaranteed natural ground.

DALES Pole means parent-level support evidence, not a definitive utility-pole, light-pole or transmission-tower classification.

Do not arbitrarily split either native category.

Use independently validated child-level evidence.

Reserve ASPRS Class 15 for transmission towers.

Use documented Class 64 user-defined poles with asset_type fields as specified.

# 9. IMPLEMENTATION ORDER — PROVE A COMPLETE VERTICAL SLICE FIRST

The most important development principle is:

**Get one real neural model through the complete pipeline before building every advanced specialist.**

Follow these acceptance stages.

## PHASE 0 — Requirements and source verification

Read `/docs` completely.

Produce:

- Requirements traceability.
- Implementation plan.
- Model compatibility manifest.
- Risk register.
- Initial project architecture.

Verify official repository URLs, release versions, checkpoint metadata and APIs.

Do not start with speculative code.

## PHASE 1 — Environment and project foundation

Build:

- New Python project.
- Reproducible CPU environment.
- Reproducible SPT GPU environment.
- Configuration system.
- Logging.
- Hash-based artifact tracking.
- Unit testing infrastructure.

Run the environment tests.

## PHASE 2 — LAS ingestion and preservation

Implement:

- Input inspection.
- CRS/unit audit.
- PDRF detection.
- Original attribute manifest.
- Immutable original point ordinals.
- Source file hashing.
- LAS read/write utilities.
- Point-preservation verification.

Create synthetic LAS tests covering multiple PDRFs.

Do not modify the original source data.

## PHASE 3 — Ground, DTM and HAG

Implement:

- Non-destructive ELM/outlier flags.
- PDAL SMRF.
- PDAL CSF.
- Ground agreement.
- DTM.
- HAG.
- Robust HAG validity.
- Degenerate Delaunay handling.
- Ground diagnostics.

Test all documented cases.

Unknown HAG must remain unknown.

Do not delete original points.

## PHASE 4 — DALES SPT v3.1.0

This is the primary neural-model milestone.

Use the exact official upstream source and configuration.

Obtain a new official checkpoint.

Verify its hash and release compatibility.

Read the exact intensity preprocessing from the actual v3.1.0 DALES loader.

Do not assume a clipping divisor.

Use official preprocessing, graph construction and superpoint partitioning.

Validate graph edges and hierarchy before inference.

Execute a real GPU forward pass on a small representative tile.

## PHASE 5 — Full-resolution restoration

Use the exact official restoration mechanism.

Enable the required original-index tracking.

Verify that predictions correspond one-to-one with the original source points.

No approximate mapping unless no exact mechanism exists and its use is formally justified, separately tested and documented.

## PHASE 6 — First actual classified LAS

Before adding optional specialists, implement:

- Basic DALES semantic output.
- SMRF/CSF ground evidence.
- Initial ontology mapping.
- Point-preserving LAS 1.4 export.
- Reopen verification.

Produce:

`Sample_PCD_las_V8_Baseline.las`

This is an explicitly labelled baseline, not the final refined production classifier.

Verify every original point and supported attribute.

This is the first major delivery milestone.

Do not delay it for GridNet, Point-SAM or advanced UI work.

## PHASE 7 — Geometry and specialist refinement

Implement and test:

- Building roof refinement.
- Vertical support detection.
- Two-pass support/wire candidate generation.
- Catenary RANSAC.
- Tower/pole/light-pole distinction.
- Road/ground refinement.
- Object IDs.
- Confidence information.

Keep all proposed geometry thresholds configurable.

Use synthetic fixtures for algorithm development.

Use the pilot annotated reference regions for accuracy assessment.

## PHASE 8 — Conditional GridNet SPT

Only after the baseline LAS is successful.

Use its official fork, checkpoint and configuration.

Inspect the actual RGB, HSV and geometry features.

Do not invent model input channels.

Run a single-tile T4 memory/time test.

Measure VRAM, host RAM and execution time.

Restore outputs to original indices.

Evaluate whether the specialist improves the target classes on sparse ALS.

Integrate only if it adds measurable value.

## PHASE 9 — Hierarchical ontology and calibrated fusion

Implement:

- Parent/child ontology mapping.
- Model competence masks.
- Probability calibration.
- Geometric evidence calibration.
- Class-specific expert routing.
- Object/superpoint pooling.
- Spatial graph checks.
- Ontology-aligned JSD.
- Confidence and uncertainty abstention.

Do not calibrate using unlabelled data.

Do not split DALES parent classes without independent evidence.

## PHASE 10 — Final production system

Produce:

`Sample_PCD_las_V8_Production.las`

Optional:

`Sample_PCD_las_V8_Production.laz`

Run the complete validation suite.

Create final reports and reproducible environment files.

# 10. TEST-DRIVEN DEVELOPMENT

Every meaningful module must have tests.

Do not wait until the entire project is written before testing it.

For each module:

1. Define its input/output contract.
2. Write tests.
3. Implement it.
4. Execute tests.
5. Diagnose failures.
6. Fix the underlying problem.
7. Rerun the tests.
8. Record evidence.
9. Integrate only after passing.

Use pytest.

## Required test categories

### LAS tests

- Read source LAS.
- Write and reopen LAS.
- Point ordering.
- XYZ integers.
- Scales and offsets.
- RGB.
- Intensity.
- Return information.
- Existing Extra Bytes.
- Classification.
- PDRF migration.
- Classification flag migration.
- Overlap.
- Scan direction.
- Edge of flight line.
- GPS time.
- Scan angle.
- Scanner channel.
- Waveform preservation where applicable.

### Ground/HAG tests

- SMRF execution.
- CSF execution.
- Ground disagreement.
- Valid Delaunay triangulation.
- Nearest-ground fallback.
- Degenerate triangulation.
- Collinear ground neighbours.
- Duplicate XY coordinates.
- Outside-bounding-box behavior.
- DTM nodata.
- Excessive nearest-ground distance.
- Unknown HAG handling.

### Neural tests

- Checkpoint loading.
- Feature dimensionality.
- Feature normalization.
- Graph construction.
- Non-empty edges.
- CutPursuit partitioning.
- Hierarchy consistency.
- Real forward pass.
- Logit shape.
- Full-resolution restoration.
- Original index mapping.

### Geometry tests

- Roof-plane fitting.
- Sloped roofs.
- Overhanging vegetation.
- Vertical structures.
- Pole/tower separation.
- Candidate wire extraction.
- Synthetic catenary fitting.
- Invalid span rejection.

### Fusion tests

- Parent/child taxonomy.
- Competence masks.
- Confidence handling.
- Calibration.
- JSD.
- Uncertainty abstention.
- No arbitrary parent-child splitting.

## Synthetic versus production testing

Synthetic fixtures are useful for proving deterministic algorithm correctness.

However:

Synthetic neural predictions must never be substituted for real production model inference.

Reports must clearly identify synthetic tests versus actual model and input tests.

# 11. NOTEBOOK QUALITY

Create:

`notebooks/SPTinVisualizer_v8_Production.ipynb`

The notebook should be clean, logically separated, easy to rerun and suitable for Colab.

Keep complex algorithms in importable source modules.

Every notebook cell should have:

- Clear title.
- Single responsibility.
- Preconditions.
- Execution logic.
- Postconditions.
- Useful errors.
- Logging.

Avoid giant cells containing unrelated operations.

## Cell execution requirements

If connected to a live Colab runtime through a working MCP integration:

- Execute cells in order.
- Inspect actual outputs.
- Capture errors.
- Fix failures.
- Re-execute repaired cells.
- Record execution results.
- Re-run the notebook in a fresh runtime where feasible.

If no live Colab connection exists:

- Validate notebook structure.
- Execute locally runnable cells.
- Run CPU integration tests.
- Test synthetic fixtures.
- Mark GPU-only cells NOT TESTED.
- Never claim full Colab execution.

Do not confuse syntax checks, local simulation and real GPU inference.

Create `CELL_TEST_REPORT.md` containing cell IDs, execution status, runtime, errors and repair evidence.

## Idempotency and resumption

The notebook must support safe reruns.

Use content hashes and configuration hashes for cached intermediate results.

Do not:

- Duplicate Extra Bytes dimensions.
- Reprocess an immutable input destructively.
- Reapply scaling.
- Recreate conflicting outputs.
- Trust stale caches.
- Lose progress after a Colab restart.

Use stage checkpoints and resumable execution.

# 12. MODEL AND CHECKPOINT PROVENANCE

Create `MODEL_PROVENANCE.md`.

For every model, record:

- Official source.
- Exact release/tag.
- Commit hash.
- Checkpoint URL.
- SHA-256.
- Configuration.
- Feature definitions.
- Normalization.
- Class taxonomy.
- License.
- Inference method.
- Full-resolution restoration method.

The DALES commercial legal-clearance restriction in Revision 3.1 must remain documented.

Research/internal use may proceed under the approved assumptions.

Do not claim that commercial deployment is legally cleared.

Never download a different checkpoint silently when the chosen source is inaccessible.

# 13. ERROR RECOVERY AND DEBUGGING

When anything fails:

1. Capture the full traceback.
2. Identify the failing module/cell.
3. Identify the violated precondition.
4. Reproduce the issue.
5. Verify the exact upstream API if the failure involves an external package.
6. Fix the smallest responsible component.
7. Run the focused regression test.
8. Run dependent integration tests.
9. Update execution documentation.

Do not:

- Suppress exceptions.
- Invent graph edges.
- Skip invalid feature dimensions.
- Change package versions randomly.
- Comment out failing assertions.
- Fabricate neural outputs.
- Bypass full-resolution mapping.
- Delete troublesome source points.
- Silently degrade the output taxonomy.

A failed optional GridNet stage must not invalidate a successful DALES baseline.

A failed geometry specialist must not corrupt the original point data.

# 14. ANTIGRAVITY TOOL USE AND SUBAGENTS

Use the available Antigravity capabilities intelligently.

If Orchestrator is available, use it for the main engineering session.

Delegate genuinely independent tasks where useful.

Potential subagent responsibilities:

- Independent code review.
- LAS conversion and preservation audit.
- SPT preprocessing/API audit.
- Environment reproducibility review.
- Unit-test completeness review.

Do not distribute the central architecture decision across competing agents.

Do not allow parallel agents to overwrite shared files or introduce incompatible APIs.

The main agent must integrate and test all contributions.

If MCP tools are available, inspect their actual schemas and capabilities before using them.

Do not pretend an unconnected service is available.

# 15. PROGRESS AND ENGINEERING RECORDS

Maintain `IMPLEMENTATION_STATUS.md` throughout development.

For every gate:

- Status: NOT STARTED / IN PROGRESS / PASSED / BLOCKED.
- Files created.
- Tests run.
- Test results.
- Execution evidence.
- Outstanding defects.
- Next dependencies.

Maintain a concise engineering changelog.

Create an `EXECUTION_REPORT.md` with:

- Environment versions.
- GPU.
- Runtime.
- Model/checkpoint hashes.
- Number of points processed.
- Stage timings.
- Peak VRAM.
- Output paths.
- Validation results.
- Errors and repairs.

Do not mark a phase as passed based on code generation alone.

# 16. FINAL OUTPUT AND ACCEPTANCE CRITERIA

The final system must deliver:

## Software

- Clean, modular source code.
- Reproducible dependency environments.
- Complete configuration.
- Tested Colab notebook.
- Unit and integration tests.
- Documentation.
- Checkpoint provenance.
- Execution reports.

## Production result

`Sample_PCD_las_V8_Production.las`

The file must:

- Be generated from the actual input LAS.
- Contain exactly 579,034 original points.
- Preserve original ordering.
- Preserve original integer XYZ.
- Preserve scales and offsets.
- Preserve supported source attributes.
- Contain genuine model predictions and validated refinement.
- Have the correct LAS classification representation.
- Contain valid Extra Bytes.
- Reopen successfully.
- Pass the point-preservation report.

A baseline output and a refined production output must be clearly distinguished.

Never label an incomplete baseline as the final production result.

If the real input or Colab runtime is unavailable, continue all independent work but report the exact blocker and do not fabricate a completed LAS.

# 17. FINAL WORKING PRINCIPLE

You are not being asked to create a large codebase as quickly as possible.

You are being asked to build a correct system in the most efficient order.

Prefer:

- One tested vertical slice over ten untested modules.
- Official preprocessing over guessed implementations.
- Reproducible dependencies over random upgrades.
- Exact indices over approximate remapping.
- Honest uncertainty over forced classifications.
- Small testable modules over giant notebook cells.
- Measurable accuracy over impressive benchmark claims.
- Actual LAS output over documentation claiming completion.

Use `/docs` as the engineering specification.

Create your own plan.

Divide the work into phases.

Execute each phase.

Test the results.

Repair failures.

Continue until the project reaches its verified acceptance criteria.

**Begin by reading every file in `/docs`, creating your implementation plan and requirements traceability matrix, and then proceed with the first implementation phase. Do not stop after planning.**