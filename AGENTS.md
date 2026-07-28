# AGENTS.md

## Project Mission

Build a reusable, lightweight, and training-ready computer vision data pipeline.

The application must discover images from configurable directory structures, run YOLO inference, generate suggested labels, support human correction, route samples according to prediction results, and export approved datasets for future model training.

The application must work on:

* A local development computer.
* A remote Linux server accessed through SSH.
* CPU-only environments.
* CUDA-enabled environments.
* Large image collections without excessive memory or GPU usage.

The application initially supports:

* Object detection.
* Instance segmentation.
* Image classification.

Design the application so additional model backends and annotation platforms can be added without changing the domain or application layers.

---

## Agent Working Rules

Act as a senior Python and computer vision engineer.

Before implementing a feature:

1. Inspect the current repository.
2. Read this file completely.
3. Read `README.md`, `config.yaml`, and relevant tests.
4. Identify the affected domain, application, infrastructure, and presentation components.
5. Create a concise implementation plan.
6. Implement the complete feature.
7. Run formatting, static checks, and tests.
8. Fix failures before finishing.
9. Update documentation when behavior or configuration changes.

Do not stop after producing only an implementation plan.

Do not leave placeholder implementations, unfinished TODO comments, or mocked production behavior unless explicitly requested.

Do not rewrite unrelated files.

Do not remove existing behavior without a clear requirement.

Never use destructive Git commands.

---

## Python Requirements

Use Python 3.10.

All code must be compatible with Python 3.10.

Use modern Python 3.10 type syntax:

```python
def load_items(paths: list[str]) -> dict[str, int]:
    ...
```

Use:

```python
str | None
list[str]
dict[str, int]
tuple[int, int]
```

Do not use legacy typing syntax when Python 3.10 syntax is available:

```python
Optional[str]
List[str]
Dict[str, int]
```

Use `from __future__ import annotations` when forward references or circular type relationships make it useful.

Do not use features introduced after Python 3.10.

---

## Architecture

Use clean architecture with strict dependency direction.

Required layers:

```text
src/
├── domain/
├── application/
├── infrastructure/
└── presentation/
```

Dependency direction:

```text
presentation
      ↓
application
      ↓
domain

infrastructure
      ↓
application and domain interfaces
```

The domain layer must not import from:

* Application.
* Infrastructure.
* Presentation.
* Ultralytics.
* FiftyOne.
* CVAT.
* FastAPI.
* Gradio.
* Streamlit.
* SQLAlchemy.
* Any concrete database or UI framework.

The application layer must not depend directly on concrete infrastructure implementations.

Infrastructure implementations must satisfy interfaces defined by the domain or application layer.

Presentation components must call application use cases instead of accessing model, database, or filesystem implementations directly.

---

## Domain Layer

The domain layer contains business concepts and rules.

Examples include:

* Dataset item.
* Image metadata.
* Prediction.
* Detection.
* Segmentation mask.
* Classification result.
* Suggested label.
* Approved label.
* Review status.
* Processing status.
* Dataset split.
* Route result.
* Model run.
* Dataset version.

Use plain Python objects, dataclasses, enums, protocols, and abstract interfaces.

Domain entities must not contain UI, filesystem, database, or framework-specific logic.

Prefer immutable value objects where practical.

Example:

```python
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class image_size:
    """Store image dimensions."""

    width: int
    height: int
```

Validate domain invariants close to the domain object.

---

## Application Layer

The application layer contains use cases and orchestration.

Examples include:

* Discover dataset files.
* Validate images.
* Register samples.
* Run model inference.
* Generate suggested labels.
* Route prediction results.
* Submit samples for review.
* Import corrected annotations.
* Approve labels.
* Assign persistent dataset splits.
* Export a YOLO dataset.
* Resume an interrupted run.
* Create a dataset version.
* Start model training.
* Compare model runs.

A use case should perform one clear workflow.

Use dependency injection through constructors.

Example:

```python
class infer_data:
    """Run inference for dataset items."""

    def __init__(
        self,
        model: model_port,
        items: item_repo,
    ) -> None:
        self._model = model
        self._items = items
```

Do not instantiate concrete repositories, model clients, or configuration loaders inside use cases.

---

## Infrastructure Layer

The infrastructure layer contains concrete integrations.

Examples include:

* Ultralytics YOLO adapter.
* FiftyOne repository.
* CVAT annotation adapter.
* SQLite repository.
* YAML configuration loader.
* Local filesystem adapter.
* Thumbnail cache.
* YOLO dataset exporter.
* Training process adapter.
* Image metadata reader.

Keep third-party objects inside infrastructure boundaries.

Convert third-party results into domain entities before returning them to the application layer.

Do not expose Ultralytics result objects, FiftyOne samples, database rows, or framework request objects to domain code.

---

## Presentation Layer

The presentation layer contains the user interface and delivery mechanisms.

The application must provide a simple browser-based UI that works locally and through SSH port forwarding.

The UI must support:

* Selecting or displaying the active configuration.
* Dataset discovery.
* Starting and stopping processing.
* Viewing processing progress.
* Reviewing predicted images.
* Viewing bounding boxes, masks, and classes.
* Filtering by processing and review status.
* Viewing no-detection samples.
* Approving labels.
* Sending samples for correction.
* Exporting approved data.
* Viewing errors and run summaries.

The UI must remain responsive for large datasets.

Do not load every full-resolution image at once.

Use:

* Pagination.
* Lazy loading.
* Cached thumbnails.
* Bounded result queries.
* Background processing queues where appropriate.
* Lightweight progress updates.
* Server-side image endpoints.

Do not embed large image collections as base64 strings.

The UI must bind to a configurable host and port.

Default server binding should be safe for SSH forwarding:

```yaml
ui:
  host: "127.0.0.1"
  port: 5151
```

Do not expose the service publicly by default.

---

## Entry Point

The application must run using:

```bash
python main.py
```

Do not use `argparse`.

Do not require command-line flags.

Load application settings from `config.yaml`.

Environment variables may override secrets and environment-specific values.

Keep `main.py` small.

`main.py` should only:

1. Load configuration.
2. Build dependencies.
3. Initialize application services.
4. Start the selected application mode.
5. Handle top-level shutdown and startup errors.

Do not place business logic in `main.py`.

Use relative imports inside packages where appropriate.

---

## Configuration Rules

All configurable behavior must be declared in `config.yaml`.

Do not hardcode:

* Dataset paths.
* Child folder names.
* Destination paths.
* Model paths.
* Device names.
* Confidence thresholds.
* NMS IoU thresholds.
* Image sizes.
* Batch sizes.
* Worker counts.
* Queue sizes.
* UI host or port.
* Class names.
* File extensions.
* Cache paths.
* Database paths.
* Dataset split ratios.
* Annotation platform URLs.
* Training parameters.

Secrets must not be stored in `config.yaml`.

Read secrets from environment variables.

Examples include:

* CVAT username.
* CVAT password.
* API tokens.
* Database credentials.

Validate configuration during startup.

Fail early with a readable message when configuration is invalid.

Do not silently substitute invalid configuration values.

Provide safe defaults only for non-sensitive settings.

---

## Dataset Discovery

Support variable dataset structures through configurable root and child paths.

Example:

```yaml
source:
  root_path: "/mnt/datasets/project"
  child_paths:
    - "data/images"
    - "data/A"
    - "data/B"
    - "data/C"
  exclude_paths:
    - "exports"
    - "cache"
  recursive: true
```

The pipeline must support:

* One child folder.
* Multiple child folders.
* Nested child folders.
* Recursive scanning.
* Configurable file extensions.
* Exclusion paths.
* Relative path preservation.
* Duplicate file detection.
* Resume after interruption.

Do not assume all projects use the same directory structure.

Use `pathlib.Path` for filesystem paths.

Resolve and validate paths safely.

Avoid following unsafe or unintended symbolic links unless explicitly configured.

---

## Supported Tasks

Support these task types:

```yaml
project:
  task: "detection"
```

Valid values:

* `detection`
* `segmentation`
* `classification`

Task-specific behavior must be implemented behind interfaces.

Do not place large conditional blocks throughout the codebase.

Prefer separate strategies or adapters.

Example:

```python
class model_port(Protocol):
    """Define model inference behavior."""

    def predict(
        self,
        items: list[data_item],
    ) -> list[prediction]:
        ...
```

---

## YOLO Inference

The first model backend is Ultralytics YOLO.

The inference configuration must support:

```yaml
model:
  weights_path: "/mnt/models/best.pt"
  device: "cuda:0"
  image_size: 640
  batch_size: 8
  half_precision: true

prediction:
  confidence: 0.40
  nms_iou: 0.60
  class_agnostic_nms: false
  maximum_detections: 300
```

The IoU setting represents the YOLO NMS IoU threshold.

Do not implement a second NMS stage unless explicitly required.

Pass confidence and NMS IoU settings to the model adapter.

Load the model only once per running worker or process.

Use inference mode.

Avoid retaining GPU tensors after results have been converted into domain entities.

Release image and prediction resources promptly.

Support CPU fallback when configured.

Do not automatically fall back to CPU after a CUDA error unless the configuration explicitly enables fallback.

Log the selected device and model during startup.

---

## Auto-Labelling

Store model output separately from approved ground truth.

Required label concepts:

```text
predictions
suggested_labels
ground_truth
```

Never overwrite approved ground-truth labels when running inference again.

Each generated label must record enough provenance to identify:

* Source model.
* Model version.
* Weights path or model identifier.
* Inference run.
* Confidence.
* NMS IoU.
* Creation time.
* Review status.

Support configurable confidence bands:

```yaml
auto_label:
  enabled: true
  auto_accept: 0.90
  review_minimum: 0.40
  reject_below: 0.40
```

Suggested behavior:

* Confidence at or above `auto_accept`: mark as `pre_approved`.
* Confidence between `review_minimum` and `auto_accept`: mark as `needs_review`.
* Confidence below `reject_below`: do not create a suggested label.
* No valid prediction: route to `no_detection`.

Do not automatically treat high-confidence predictions as permanent ground truth unless explicitly enabled.

Allow class-specific thresholds.

---

## Human Review and Correction

Use FiftyOne for dataset exploration and review.

Use CVAT or another configurable annotation backend for detailed correction.

Keep these integrations behind interfaces.

The workflow must support:

```text
prediction
    ↓
suggested label
    ↓
human review or correction
    ↓
approved ground truth
    ↓
training export
```

Required review statuses:

* `new`
* `inferred`
* `pre_approved`
* `needs_review`
* `in_annotation`
* `reviewed`
* `approved`
* `rejected`
* `exported`
* `failed`

Support these label outcomes:

* Accepted unchanged.
* Modified.
* Deleted.
* Created by a human.

Keep an audit trail for review changes.

Do not discard the original prediction after correction.

---

## No-Detection Workflow

Treat no-detection samples as a separate review category.

A no-detection result must not automatically become a confirmed negative.

Possible outcomes include:

* True negative.
* False negative.
* Unsupported class.
* Invalid image.
* Inference failure.
* Low-confidence prediction rejected by thresholds.

Use distinct statuses and reason codes.

Example:

```yaml
routing:
  no_detection:
    destination_path: "/mnt/work/no_detection"
    review_required: true

  confirmed_negative:
    destination_path: "/mnt/work/confirmed_negative"
```

A human-confirmed false negative should become a high-priority training sample after annotation.

---

## Routing

Routing must be configuration-driven.

Support destinations for:

* Pre-approved samples.
* Review-required samples.
* No-detection samples.
* Confirmed negatives.
* Rejected samples.
* Failed samples.
* Approved samples.
* Exported datasets.

Default to copying files instead of moving them.

Support:

```yaml
operation:
  mode: "copy"
  dry_run: true
  overwrite: false
  preserve_structure: true
```

Destructive operations must be explicit.

Never delete or overwrite source data by default.

Validate that destination paths do not unintentionally overlap source paths.

---

## Dataset Versioning

Every training export must create an immutable dataset version.

Example:

```text
exports/
└── dataset_v001/
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    ├── labels/
    │   ├── train/
    │   ├── val/
    │   └── test/
    ├── data.yaml
    ├── manifest.jsonl
    └── version.json
```

Never continuously mutate a single unversioned training directory.

Record:

* Dataset version.
* Parent version.
* Creation time.
* Source image count.
* Approved image count.
* Train, validation, and test counts.
* Class distribution.
* Model used for auto-labelling.
* Review run.
* Export settings.
* File hashes where appropriate.

---

## Dataset Splitting

Dataset assignments must be persistent.

Do not randomly reassign existing samples during every export.

Support:

```yaml
split:
  strategy: "grouped"
  group_field: "collection_session"
  train: 0.80
  val: 0.10
  test: 0.10
  seed: 42
  preserve_existing: true
```

When available, group related samples by:

* Video.
* Camera.
* Capture session.
* Location.
* Sequence.
* Subject or collection identifier.

Prevent near-identical frames from being placed across training and validation or test sets.

The test set should remain stable unless the user explicitly requests a new test split.

---

## Persistence

Use persistent storage for processing state.

SQLite is acceptable as the default lightweight storage backend.

Store at least:

* Source path.
* Relative path.
* File hash.
* Image dimensions.
* Task type.
* Processing status.
* Review status.
* Prediction count.
* Maximum confidence.
* Route decision.
* Route reason.
* Destination path.
* Model run.
* Dataset split.
* Error message.
* Processing time.
* Creation and update timestamps.

Use database pagination.

Do not load the entire manifest into memory for normal UI operations.

Database access must be implemented behind an interface.

---

## Performance Requirements

The application must be efficient and lightweight.

Prevent uncontrolled CPU, memory, disk, and GPU usage.

Use:

* Configurable batch size.
* Bounded queues.
* Configurable worker count.
* Lazy iteration.
* Streaming filesystem discovery.
* Thumbnail caching.
* Database pagination.
* Batched database writes.
* Reusable model instances.
* Inference mode.
* Mixed precision when supported and configured.
* Prompt resource cleanup.
* Resume support.

Avoid:

* Loading all images into memory.
* Loading full-resolution images for list views.
* Starting one process per image.
* Unbounded task creation.
* Repeated model loading.
* Repeated full-directory scans during UI refresh.
* Recomputing existing thumbnails.
* Reprocessing successfully completed files without a reason.
* Holding model result tensors longer than necessary.

Use generators where they improve memory behavior and readability.

Do not add concurrency unless it provides measurable value.

Prefer a simple bounded pipeline over complex parallelism.

---

## Naming Rules

Use `snake_case` for:

* Functions.
* Methods.
* Variables.
* Modules.
* Package names.

Class names may use `PascalCase` when conventional and clearer.

Function and method names must contain no more than three words.

Words are separated by underscores.

Allowed examples:

```python
load_config()
scan_files()
run_inference()
save_result()
route_item()
export_data()
```

Avoid names such as:

```python
load_and_validate_application_config()
scan_all_nested_dataset_image_files()
process_and_route_inference_result()
```

Choose names that are short but still precise.

Do not shorten names into unclear abbreviations.

Good:

```python
image_path
batch_size
review_state
```

Avoid:

```python
img_p
bs
rv_st
```

---

## Function Design

Functions and methods must:

* Have one clear responsibility.
* Use explicit inputs and outputs.
* Remain short when practical.
* Avoid deeply nested branches.
* Avoid hidden global state.
* Avoid unrelated side effects.
* Be independently testable.
* Return domain objects instead of framework-specific objects.

Prefer guard clauses.

Avoid unnecessary `else` blocks after returns.

Good:

```python
def load_image(path: Path) -> image_data:
    """Load image data."""

    if not path.exists():
        raise FileNotFoundError(path)

    return reader.read(path)
```

Do not create abstractions that have only one trivial use unless they protect an architectural boundary or improve testing.

---

## Interfaces

Use `Protocol` or abstract base classes for architectural boundaries.

Examples:

* Model inference.
* Dataset repository.
* Annotation backend.
* File storage.
* Manifest repository.
* Dataset exporter.
* Thumbnail cache.
* Training runner.
* Clock or identifier provider when deterministic testing requires it.

Prefer `Protocol` for structural interfaces where practical.

Example:

```python
from typing import Protocol


class item_repo(Protocol):
    """Define dataset item storage."""

    def save_items(
        self,
        items: list[data_item],
    ) -> None:
        ...

    def get_pending(
        self,
        limit: int,
    ) -> list[data_item]:
        ...
```

Interfaces must describe application needs, not mirror third-party APIs.

---

## Docstrings

Use simple one-line docstrings.

Every public module, class, function, and method should have a concise docstring when its purpose is not already completely obvious.

Examples:

```python
def scan_files(root: Path) -> list[Path]:
    """Find supported dataset files."""
```

```python
class yolo_adapter:
    """Run inference using a YOLO model."""
```

Do not write long parameter-by-parameter docstrings.

Do not repeat type hints in docstrings.

Do not write meaningless docstrings such as:

```python
"""Initialize the class."""
```

Keep docstrings factual and short.

---

## Comments

Prefer readable code over comments.

Add comments only when they explain:

* A non-obvious decision.
* A performance tradeoff.
* A third-party limitation.
* A safety requirement.
* A domain rule that code alone does not clearly communicate.

Do not narrate obvious operations.

Remove stale comments when behavior changes.

---

## Logging

Use structured, readable logging.

Every log line must begin with:

```text
[YYYY-MM-DD] [HH:MM:SS.fff] [LEVEL] [COMPONENT]
```

Example:

```text
[2026-07-27] [14:25:13.042] [INFO] [INFERENCE] Loaded model best.pt on cuda:0
```

Recommended format:

```python
LOG_FORMAT = (
    "[%(asctime)s.%(msecs)03d] "
    "[%(levelname)s] "
    "[%(name)s] "
    "%(message)s"
)
```

Configure the date format so the output becomes:

```text
[2026-07-27] [14:25:13.042]
```

A custom formatter may be used when required.

Use standard logging levels consistently:

* `DEBUG`: Detailed diagnostic information.
* `INFO`: Normal lifecycle and progress information.
* `WARNING`: Recoverable or unexpected behavior.
* `ERROR`: Failed operation requiring attention.
* `CRITICAL`: Application cannot continue safely.

Log:

* Application startup and shutdown.
* Active configuration file.
* Source and destination paths.
* Selected model and device.
* Processing run identifiers.
* Batch progress.
* Routing summaries.
* Review and export summaries.
* Recoverable failures.
* Full exception context at boundaries.

Do not log:

* Passwords.
* Tokens.
* Complete secret environment variables.
* Excessive per-image messages at `INFO`.
* Raw large model outputs.
* Sensitive image content.

Use periodic progress summaries instead of logging every file at normal log levels.

---

## Error Handling

Use domain-specific exceptions where they improve clarity.

Catch exceptions at meaningful boundaries.

Do not use bare `except`.

Do not silently ignore exceptions.

Preserve exception context:

```python
try:
    config = loader.load(path)
except OSError as exc:
    raise config_error("Unable to read configuration") from exc
```

A single corrupt image must not terminate an entire dataset run unless fail-fast behavior is configured.

Record failed samples with a clear reason.

Fatal startup failures must produce a clear message and non-zero exit status.

---

## Testing

Use `pytest`.

Create tests for:

* Configuration validation.
* Dataset discovery.
* Include and exclude paths.
* Duplicate detection.
* Confidence routing.
* NMS configuration forwarding.
* No-detection routing.
* Review status transitions.
* Dataset split persistence.
* Export structure.
* Resume behavior.
* Error handling.
* Model adapter conversion.
* Repository implementations.
* Path safety.
* Dry-run behavior.

Use unit tests for domain and application logic.

Use integration tests for:

* SQLite.
* Filesystem operations.
* YOLO adapter boundaries.
* FiftyOne integration.
* CVAT integration.
* Dataset export.

Do not require a GPU for the default unit-test suite.

Mock interfaces, not internal implementation details.

Tests must be deterministic.

Use temporary directories for filesystem tests.

Do not depend on developer-specific absolute paths.

Before finishing, run:

```bash
python -m pytest
```

Also run the configured formatter, linter, and type checker.

---

## Code Quality Tools

Use lightweight and Python 3.10-compatible tooling.

Preferred tools:

* `ruff` for formatting and linting.
* `mypy` for static type checking.
* `pytest` for testing.

Configuration should be stored in `pyproject.toml` where practical.

The repository must provide clear commands for:

```bash
ruff format .
ruff check .
mypy src
python -m pytest
```

Do not add multiple overlapping formatters or linters without a clear reason.

---

## Dependency Rules

Create and maintain `requirements.txt`.

Pin dependencies to compatible versions or bounded ranges.

Do not include unused packages.

Separate optional heavy integrations when useful:

```text
requirements.txt
requirements-dev.txt
requirements-cvat.txt
requirements-fiftyone.txt
```

However, keep the default installation process simple.

Before adding a dependency:

1. Confirm the standard library cannot solve the problem clearly.
2. Confirm the package is maintained.
3. Confirm Python 3.10 support.
4. Consider package size and startup impact.
5. Document why it is required.

Do not add a full framework for a small utility problem.

---

## Required Documentation

Maintain `README.md`.

The README must explain:

1. Project purpose.
2. Main features.
3. Architecture.
4. Supported task types.
5. Requirements.
6. Installation.
7. Configuration.
8. Local execution.
9. Remote-server execution.
10. SSH port forwarding.
11. Auto-labelling workflow.
12. Human correction workflow.
13. Dataset export.
14. Training workflow.
15. Testing and quality commands.
16. Troubleshooting.
17. Security considerations.
18. Current limitations.

Include exact setup commands.

Example local execution:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

Example SSH forwarding:

```bash
ssh -N \
  -L 5151:127.0.0.1:5151 \
  -L 8080:127.0.0.1:8080 \
  user@server_ip
```

Document how to open the forwarded services locally:

```text
FiftyOne: http://127.0.0.1:5151
CVAT:     http://127.0.0.1:8080
```

Never place real credentials, internal addresses, or private dataset paths in documentation.

Use placeholders.

---

## README Accuracy

Whenever behavior changes:

* Update related README sections.
* Update configuration examples.
* Update setup commands.
* Update architecture diagrams when boundaries change.
* Update supported features and limitations.

Do not document features that are not implemented.

Do not leave commands in the README that have not been verified.

---

## Requirements File

Create `requirements.txt`.

It must contain runtime dependencies required to run the application.

Development-only packages should be placed in `requirements-dev.txt` when appropriate.

Every dependency must be:

* Necessary.
* Compatible with Python 3.10.
* Documented.
* Version constrained.
* Importable in the supported environment.

Do not guess package versions without checking compatibility.

Keep GPU-specific installation instructions separate when the package requires a platform-specific installation command.

Do not assume one CUDA version works for every server.

---

## Security

The default remote workflow uses SSH port forwarding.

Bind local services to `127.0.0.1` unless public exposure is explicitly configured.

Do not expose FiftyOne, CVAT, or the application UI directly to the internet without:

* Authentication.
* TLS.
* Firewall restrictions.
* Reverse-proxy configuration.
* Explicit user approval.

Do not commit:

* `.env`.
* Passwords.
* API tokens.
* Private keys.
* Dataset contents.
* Model weights.
* Database files.
* Generated thumbnails.
* Exported training data.

Maintain an appropriate `.gitignore`.

Validate user-controlled paths and filenames.

Prevent path traversal outside configured roots.

---

## Expected Repository Structure

Use this structure as the starting target:

```text
.
├── AGENTS.md
├── README.md
├── requirements.txt
├── requirements-dev.txt
├── config.yaml
├── pyproject.toml
├── main.py
├── .env.example
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── domain/
│   │   ├── __init__.py
│   │   ├── entities/
│   │   ├── enums/
│   │   ├── errors/
│   │   ├── rules/
│   │   └── ports/
│   ├── application/
│   │   ├── __init__.py
│   │   ├── dto/
│   │   ├── services/
│   │   └── use_cases/
│   ├── infrastructure/
│   │   ├── __init__.py
│   │   ├── annotation/
│   │   ├── cache/
│   │   ├── config/
│   │   ├── datasets/
│   │   ├── filesystem/
│   │   ├── inference/
│   │   ├── persistence/
│   │   └── training/
│   └── presentation/
│       ├── __init__.py
│       ├── api/
│       └── ui/
└── tests/
    ├── unit/
    ├── integration/
    └── fixtures/
```

Do not create empty architectural layers merely to satisfy the structure.

Each created module must have a clear purpose.

---

## Initial Configuration Shape

Use a configuration structure similar to:

```yaml
project:
  name: "cv_data_pipeline"
  task: "detection"

source:
  root_path: "/mnt/dataset"
  child_paths:
    - "data/images"
  exclude_paths:
    - "exports"
    - "cache"
  recursive: true
  extensions:
    - ".jpg"
    - ".jpeg"
    - ".png"

model:
  backend: "ultralytics"
  weights_path: "/mnt/models/best.pt"
  device: "cuda:0"
  image_size: 640
  batch_size: 8
  half_precision: true
  cpu_fallback: false

prediction:
  confidence: 0.40
  nms_iou: 0.60
  class_agnostic_nms: false
  maximum_detections: 300

auto_label:
  enabled: true
  auto_accept: 0.90
  review_minimum: 0.40
  reject_below: 0.40
  preserve_predictions: true
  prediction_field: "predictions"
  suggestion_field: "suggested_labels"
  ground_truth_field: "ground_truth"

routing:
  pre_approved:
    destination_path: "/mnt/work/pre_approved"
  needs_review:
    destination_path: "/mnt/work/needs_review"
  no_detection:
    destination_path: "/mnt/work/no_detection"
  confirmed_negative:
    destination_path: "/mnt/work/confirmed_negative"
  rejected:
    destination_path: "/mnt/work/rejected"
  failed:
    destination_path: "/mnt/work/failed"

operation:
  mode: "copy"
  dry_run: true
  overwrite: false
  preserve_structure: true

annotation:
  backend: "cvat"
  url: "http://127.0.0.1:8080"
  username_env: "CVAT_USERNAME"
  password_env: "CVAT_PASSWORD"

split:
  strategy: "grouped"
  group_field: "collection_session"
  train: 0.80
  val: 0.10
  test: 0.10
  seed: 42
  preserve_existing: true

export:
  root_path: "/mnt/exports"
  format: "yolo"
  approved_only: true
  copy_media: true
  versioned: true

storage:
  database_path: "/mnt/work/pipeline.db"
  cache_path: "/mnt/work/cache"
  thumbnail_path: "/mnt/work/cache/thumbnails"

runtime:
  worker_count: 2
  queue_size: 32
  resume: true
  log_level: "INFO"

ui:
  host: "127.0.0.1"
  port: 5151
  page_size: 40
  preload_pages: 1
```

Create typed configuration models.

Do not pass unstructured dictionaries throughout the application.

---

## Definition of Done

A task is complete only when:

* The requested behavior is implemented.
* Architecture boundaries remain valid.
* Type hints are present.
* Public code has concise one-line docstrings.
* No function or method name exceeds three words.
* Configuration contains no new hardcoded operational values.
* Logging follows the required format.
* Errors are handled clearly.
* Tests cover the new behavior.
* Existing tests pass.
* Formatting passes.
* Linting passes.
* Type checking passes.
* `README.md` is updated.
* `requirements.txt` is updated when dependencies change.
* The application still runs through `python main.py`.
* No `argparse` usage has been introduced.
* No secrets or machine-specific files have been committed.
* The final response summarizes changed files and verification commands.

---

## Initial Build Request

When this repository contains no implementation, build the first working version with this scope:

1. Create the clean architecture directory structure.
2. Create typed YAML configuration loading and validation.
3. Implement configurable image discovery.
4. Implement SQLite processing state.
5. Implement the Ultralytics YOLO adapter.
6. Support detection first while preserving interfaces for segmentation and classification.
7. Forward confidence and NMS IoU settings to YOLO.
8. Store predictions separately from approved labels.
9. Implement pre-approved, review, no-detection, rejected, and failed routing.
10. Default to dry-run and copy mode.
11. Create a lightweight review UI suitable for SSH forwarding.
12. Generate and cache thumbnails.
13. Support resumable processing.
14. Implement versioned YOLO export.
15. Add unit and integration tests.
16. Create `README.md`.
17. Create `requirements.txt` and `requirements-dev.txt`.
18. Create `.env.example`.
19. Create `.gitignore`.
20. Verify that the application starts with:

```bash
python main.py
```

Implement the smallest complete and maintainable version of this workflow.

Do not build unnecessary features before the first end-to-end flow works.
