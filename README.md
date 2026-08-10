# CV Data Pipeline

A lightweight, reusable computer-vision ingestion pipeline for discovering image
collections, running Ultralytics YOLO inference, reviewing suggested labels, routing
samples, and exporting approved ground truth as immutable YOLO dataset versions.

The first release provides a complete object-detection workflow. Its model and label
interfaces preserve room for segmentation and classification adapters, but those
tasks are not yet export-complete.

## Main features

- Configurable recursive discovery across one or more child folders.
- Extension filtering, exclusion paths, safe symlink handling, relative path
  preservation, image validation, and SHA-256 duplicate detection.
- Lazy, reusable Ultralytics model loading with bounded batches.
- Explicit forwarding of confidence and YOLO NMS IoU settings.
- CPU and CUDA device configuration, with opt-in CPU fallback only.
- Separate persistent storage for predictions, suggested labels, and approved
  ground truth.
- Confidence-band and class-specific auto-label routing.
- Separate no-detection review with reason codes.
- Dry-run copy routing by default.
- SQLite state, pagination, audit history, and interrupted-run recovery.
- Lazy server-side annotated thumbnails.
- Browser review and bounding-box correction with audited approval and rejection.
- Deterministic, persistent grouped splits and immutable versioned YOLO export.
- Local-only UI binding suitable for SSH port forwarding.

## Architecture

The code follows clean architecture:

```text
presentation/ui
      |
      v
application/services ---> domain ports, entities, rules
      ^                         ^
      |                         |
infrastructure adapters --------+
```

- `src/domain`: framework-free entities, states, ports, errors, and business rules.
- `src/application`: discovery, inference, routing, review, and export orchestration.
- `src/infrastructure`: YAML/Pydantic configuration, SQLite, filesystem, thumbnails,
  Ultralytics, and YOLO export.
- `src/presentation`: the standard-library HTTP review server.
- `src/bootstrap.py`: dependency composition.
- `main.py`: configuration, startup, and top-level shutdown handling only.

Third-party YOLO objects are converted at the infrastructure boundary. Application
services depend on protocols rather than concrete repositories or model clients.

## Supported tasks

| Task | Inference conversion | Review | YOLO export |
| --- | --- | --- | --- |
| Detection | Supported | Supported | Supported |
| Instance segmentation | Adapter preserves polygons | Preview uses boxes | Not yet polygon export |
| Classification | Adapter preserves top-one class | Basic preview | Not yet classification export |

Use `project.task: "detection"` for the complete first-release workflow.

## Requirements

- Python 3.10
- Linux, macOS, or another environment supported by the dependencies
- CPU, or a correctly installed CUDA-compatible PyTorch environment
- Local YOLO weights compatible with the selected task

The runtime dependencies are Pydantic, PyYAML, Pillow, and Ultralytics. SQLite and the
web server use the Python standard library.

## Installation

This workspace uses the requested shared virtual environment:

```bash
cd /opt/personal/ingestion_pipeline
/opt/personal/.personal-venv/bin/python -m pip install -r requirements.txt
```

For development checks:

```bash
/opt/personal/.personal-venv/bin/python -m pip install -r requirements-dev.txt
```

On a different computer, create a Python 3.10 environment:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Ultralytics installs PyTorch through its normal dependency chain. For CUDA, follow
the PyTorch installation command for the server's exact driver and CUDA platform;
do not assume one CUDA wheel works on every machine.

## Configuration

All operational behavior is in `config.yaml`. Source and model paths plus the selected
CPU/CUDA device are deployment-specific. The safety-oriented settings keep:

- routing in dry-run mode;
- routing in copy mode rather than move mode;
- SQLite and thumbnails under ignored `var/`;
- exports under ignored `exports/`;
- the UI bound to `127.0.0.1:5151`.

Before inference, set at least:

```yaml
project:
  task: "detection"
  class_names:
    0: "object"

source:
  root_path: "/path/to/dataset"
  child_paths:
    - "data/A"
    - "data/B"
    - "data/C"

model:
  weights_path: "/path/to/models/best.pt"
  device: "cpu"

export:
  root_path: "exports"
  name_prefix: "my_dataset"
```

All configured child folders are discovered by one **Discover** action and share the
same review and export workflow. Paths stay relative to `root_path`, so the example
registers `data/A`, `data/B`, and `data/C` together while preserving those paths.
`export.name_prefix` controls the immutable export directory name; it may contain
letters, numbers, underscores, and hyphens.

CUDA example:

```yaml
model:
  device: "cuda:0"
  half_precision: true
  cpu_fallback: false
```

`cpu_fallback` must be explicitly enabled if a CUDA failure may retry on CPU. Invalid
tasks, thresholds, split ratios, unknown keys, unsafe child paths, and route/source
containment fail at startup with a readable error.

The CVAT username and password are never stored in YAML. If a future correction
adapter needs them, provide the environment variables named by
`annotation.username_env` and `annotation.password_env`:

```bash
export CVAT_USERNAME="your-user"
export CVAT_PASSWORD="your-password"
```

## Local execution

### Moving directory contents

`tools/move_contents.py` moves every direct entry in one directory, including hidden
files and nested folders, into another directory. Edit `SOURCE_DIR`, `DEST_DIR`,
`DRY_RUN`, and `OVERWRITE` in the configuration block, then run:

```bash
python tools/move_contents.py
```

Its default configuration changes `images/test/*` into `images/test/images/*` for
the `nvr8_v001_balanced` export. Set `DRY_RUN = True` to preview the operation.
Existing destination names are rejected unless `OVERWRITE = True`; enabling overwrite
can permanently replace files or directories with matching names.

### Moving event images by date

`tools/move_event_images.py` moves image files from date folders shaped like:

```text
SOURCE_ROOT/{usecase}/{ip}/YYYY-MM-DD/child-folder/image.jpg
```

into:

```text
DESTINATION_ROOT/{usecase}/{ip}/YYYY-MM-DD/child-folder/image.jpg
```

The start and end dates are inclusive. The tool has no command-line arguments; edit
`tools/event_move.yaml` instead. One configuration can contain multiple use-case/IP
jobs:

```yaml
source_root: "/path/to/events/images"
destination_root: "/path/to/events_storage"

jobs:
  - usecase: "usecase_a"
    ip: "192.0.2.10"
    start_date: "2026-06-25"
    end_date: "2026-07-26"
  - usecase: "usecase_b"
    ip: "192.0.2.11"
    start_date: "2026-07-01"
    end_date: "2026-07-10"

extensions: [".jpg", ".jpeg", ".png"]
preserve_structure: true
worker_count: 1
queue_size: 32
progress_interval: 500
overwrite: false
dry_run: true
cleanup_empty_dirs: true
log_level: "INFO"
```

Use `preserve_structure: true` to keep child folders below each date. Set it to
`false` to place every nested image directly in the destination date directory;
duplicate filenames are skipped rather than silently overwritten. Unsupported files
and symbolic links remain in the source.

Run a preview first:

```bash
cd /opt/personal/ingestion_pipeline
/opt/personal/.personal-venv/bin/python tools/move_event_images.py
```

After checking the selected date-directory count and planned-file progress, change
`dry_run` to `false` and run the same command. When source and destination use the
same filesystem, moves use fast atomic renames. Across filesystems, each image is
copied to a temporary destination file, size-checked, atomically published, and only
then removed from the source. Empty source child/date directories are removed when
`cleanup_empty_dirs` is enabled.

Keep `worker_count: 1` for a rotating destination HDD to avoid seek contention. Try
`2` to `4` only when the destination is SSD/NVMe and compare the logged files/second
and MiB/second. `queue_size` bounds memory and pending work; it should normally be a
small multiple of `worker_count`. Existing destination images remain untouched unless
`overwrite: true` is explicitly configured.

Run from the repository root without flags:

```bash
/opt/personal/.personal-venv/bin/python main.py
```

Open:

```text
Pipeline UI: http://127.0.0.1:5151
```

The model is not loaded at server startup. In the UI:

1. Select **Discover** to register new images.
2. Select **Start processing** to run pending batches.
3. Filter cards by processing, review, or route state.
4. Approve suggestions, stage samples for correction, or reject them.
5. Select **Export approved** to create a new dataset version.

**Stop safely** requests a stop after the active batch. On the next application
startup, items left in `processing` state return to `pending`, while completed items
remain complete.

## UI walkthrough

The UI is a workflow dashboard with a detection bounding-box editor. It is not a live
video viewer. Use it in this order: discover files, process them, inspect the results,
correct boxes when necessary, record human decisions, and export approved ground
truth.

![Numbered CV Data Pipeline UI walkthrough](docs/images/ui-walkthrough.png)

The screenshot uses the real UI layout with a synthetic, privacy-safe camera scene.
The numbered controls are:

1. **Discover** scans the configured source folders and registers previously unseen
   images in SQLite. It validates images and suppresses duplicate file hashes, but it
   does not run YOLO.
2. **Start processing** starts a background inference run for pending images. The
   model is loaded on first use and reused for subsequent batches. The button reads
   **Processing…** during the run and **Finished** when all pending images are done.
3. **Filters** limit the cards by processing, review, and route status. Filters do
   not modify any data.
4. **Sample card** shows the annotated thumbnail, relative filename, three status
   badges, prediction count, maximum confidence, and routing reason.
5. **Approve / Correct / Reject** records the human decision. Invalid actions are
   disabled until processing reaches a compatible review state.
6. **Approve all positives** bulk-approves completed positive suggestions and saved
   positive corrections. It excludes no-detection samples.
7. **Export approved** creates the next immutable YOLO dataset version using approved
   ground truth only.

The current toolbar also includes **Remove all approved**, which safely returns active
approvals to `needs_review`. It is documented in detail under
[Removing all approvals](#removing-all-approvals).

![CV Data Pipeline UI workflow](docs/images/ui-workflow.svg)

### Your first UI session

1. Start the server and open `http://127.0.0.1:5151`.
2. Click **Discover** once. A message such as `Registered 120 new images` means those
   files were added to the database. Clicking it again is safe: unchanged files are
   not duplicated. While scanning, the button reads **Discovering…** and the terminal
   reports progress, rate, invalid files, and duplicates.
3. Newly discovered cards begin as `pending`, `new`, and `unrouted`. Do not click
   **Approve** yet because no suggested labels exist.
4. Click **Start processing**. The request starts background work and returns
   immediately.
5. The page watches the background run and refreshes automatically when it finishes.
   The refreshed cards request newly versioned annotated thumbnails, so completed
   predictions display their boxes without a manual cache refresh. Use **Stop
   safely** if needed; it stops after the active batch.
6. When a card says `completed`, inspect its boxes, confidence, review status, and
   route reason.
7. Apply one human decision:

   - **Approve** accepts the suggested boxes unchanged as ground truth.
   - **Correct** opens the in-browser bounding-box editor described below.
   - **Reject** excludes the sample from training without deleting its prediction.

8. Filter `Review = approved` to check what will be exported. If the positive
   predictions do not need individual inspection, use **Approve all positives**
   instead.
9. Click **Export approved**. Export runs in the background, the button reports
   progress, and the completed version path appears beside it, such as
   `exports/my_dataset_v001`.

### Discovery performance

Discovery walks the source tree as a stream and validates/hashes new images using a
bounded worker pool. Paths already registered in the active SQLite database are
skipped before hashing, so repeated discovery is much faster. Configure the worker
count and log frequency under `runtime`:

```yaml
runtime:
  discovery_workers: 4
  discovery_log_interval: 500
```

`discovery_workers` may be set from 1 through 16. Four is a reasonable starting point
for local SSD storage. A network mount or busy spinning disk may perform better with
one or two workers; fast NVMe storage may benefit from eight. Measure the reported
images-per-second rate rather than assuming more workers is always faster.

`discovery_log_interval` controls how many newly examined image candidates pass
between progress lines. Previously registered paths do not need to be read again.
Example output:

```text
[INFO] [DISCOVERY] Scanning ... with 4 workers and 24000 registered paths
[INFO] [DISCOVERY] Discovery progress: examined=500 valid=498 invalid=2 duplicates=0 rate=...
[INFO] [DISCOVERY] Discovery finished: examined=1000 valid=997 invalid=3 duplicates=0 rate=...
```

### Bulk approval

**Approve all positives** works across the complete database, not only the current
page or active filters. The button reads **Approving…** while the request is active.
The service reads candidate labels in bounded batches and writes each batch in one
SQLite transaction while preserving an individual audit event for every item. It
approves:

- completed `pre_approved` or `needs_review` items with non-empty suggestions;
- `reviewed` items with non-empty corrected ground truth.

It deliberately skips:

- `no_detection` routes and empty-label corrections;
- pending, processing, failed, rejected, or currently edited items;
- records that are already approved or exported.

The confirmation dialog states whether routing is dry-run or active. When
`operation.dry_run` is `false`, bulk approval also performs the configured copy/move
routing for every newly approved item. After bulk approval, click **Export approved**
to create the immutable dataset version.

Configure the transaction size under `runtime`:

```yaml
runtime:
  approval_batch_size: 500
```

The supported range is 1 through 2,000. A value of 500 substantially reduces
transaction overhead while keeping memory bounded. SQLite performance is usually
best when `storage.database_path` is on SSD or NVMe. With `operation.dry_run: true`,
bulk approval performs no media copies; with dry-run disabled, filesystem routing
can still dominate approval time.

### Removing all approvals

**Remove all approved** clears the active selection for both `approved` and
`exported` records. It works across the complete database, not only the visible page
or filters. After confirmation, it:

- changes every item whose current review status is `approved` or `exported` to
  `needs_review`;
- changes its route to `needs_review` with reason `bulk_approval_removed`;
- deletes its approved `ground_truth` record;
- preserves predictions and suggested labels so the model result can be reviewed
  again;
- writes a separate `remove_approval` audit event for every changed item.

Existing immutable export folders, source images, and previously routed file copies
are never deleted or moved. Resetting an `exported` record changes only active
database selection state; the old version remains a historical snapshot. The
destination recorded on each returned database item is cleared because it is no
longer approved. After choosing and approving a different set, **Export approved**
creates the next version containing that new selection.

Removal uses the same `runtime.approval_batch_size` setting as bulk approval. Each
bounded batch is selected, updated, cleared, and audited inside one SQLite
transaction. The UI button reads **Removing…** while the request is active and is
disabled during an export to avoid changing its approval snapshot.

### Correcting bounding boxes

Click **Correct** on a processed card to open the full-resolution editor:

![In-browser bounding-box correction editor](docs/images/label-editor.png)

The editor starts from saved human ground truth when it exists; otherwise it starts
from the model suggestions. It supports all required correction outcomes:

- **Move a box:** click it, then drag from inside the rectangle.
- **Resize a box:** select it, then drag the yellow square at its lower-right corner.
- **Change a class:** select the box and edit **Class ID** or **Class name**.
- **Create a missing box:** choose **Draw new box**, then drag over the object.
- **Delete a false detection:** select the box and choose **Delete selected**.
- **Undo the editing session:** choose **Reset labels** to restore the labels that
  were loaded when the editor opened.

Choose one save action:

- **Save for review** stores the corrected labels as ground truth, changes the review
  status to `reviewed`, and returns the item to the `needs_review` route. You can then
  inspect its card and click **Approve**.
- **Save & approve** stores the same corrected ground truth and immediately approves
  it for export.

Card actions and the correction editor preserve the active filters, page, and scroll
position. The browser also remembers the last dashboard view for the same UI address,
so reopening the application resumes that view. Labels, review statuses, and approvals
are stored independently in SQLite and remain saved even when the browser or server is
closed.

Deleting every box and choosing **Save & approve** asks for confirmation and records a
human-confirmed negative. Original model predictions and suggested labels remain
stored separately, so editing never destroys inference provenance.

### Reading a sample card

The three badges have different meanings and may legitimately contain different
values:

| Card field | Question it answers | Common values |
| --- | --- | --- |
| Processing | Did the machine finish handling the file? | `pending`, `processing`, `completed`, `failed` |
| Review | What must a human do next? | `new`, `pre_approved`, `needs_review`, `in_annotation`, `approved`, `rejected`, `exported` |
| Route | Which workflow category/destination was selected? | `unrouted`, `pre_approved`, `needs_review`, `no_detection`, `confirmed_negative`, `approved`, `rejected`, `failed` |
| Predictions | How many original model detections were stored? | `0`, `1`, `2`, and so on |
| Max confidence | How confident was the strongest eligible detection? | From `0.000` to `1.000` |
| Route reason | Why was that route selected? | `confidence_auto_accept`, `confidence_needs_review`, `no_valid_prediction`, `human_approved` |

The badge order is always **processing**, **review**, then **route**.

The filters are combined with **AND**. For example:

```text
Processing = completed
Review     = needs_review
Route      = no_detection
```

shows only images that finished inference, still need a human decision, and had no
eligible detection. Leaving a filter at **All** means that field is not restricted.
Choose the values and then click **Apply filters**.

### Processing filter values

Processing describes only the machine-side image workflow. It does not say whether a
human accepted the labels.

| Processing value | Meaning | What to do |
| --- | --- | --- |
| `pending` | Discovered and stored, but YOLO has not claimed the image yet | Start or resume processing |
| `processing` | The image belongs to the batch currently being inferred | Wait; **Stop safely** finishes the current batch first |
| `completed` | Inference and initial routing finished successfully | Use the Review and Route badges to decide what comes next |
| `failed` | Inference, conversion, persistence, or routing failed | Inspect the error text and use the `failed` filters |

Processing normally follows:

```text
pending -> processing -> completed
                     \-> failed
```

### Review filter values

Review describes the label's human-review lifecycle. This is the most useful filter
for deciding what work remains.

| Review value | Meaning | Available or expected next action |
| --- | --- | --- |
| `new` | Just discovered; no inference suggestion exists yet | Start processing; Approve is intentionally unavailable |
| `inferred` | Internal transition after model inference and before confidence routing | Normally too brief to appear in the UI; wait or refresh if seen |
| `pre_approved` | High-confidence suggested boxes exist, but they are not permanent ground truth | Inspect, then **Approve**, **Correct**, or **Reject** |
| `needs_review` | A human decision is required because confidence was moderate or no eligible box remained | Inspect the Route badge; then **Approve**, **Correct**, or **Reject** |
| `in_annotation` | **Correct** was opened and an editing session is active | Continue editing and save, or reject the sample |
| `reviewed` | Corrected labels were saved with **Save for review**, but not finally approved | Inspect, then **Approve**, edit again, or reject |
| `approved` | A human accepted suggested or corrected labels as ground truth | Eligible for export; correction and rejection remain possible before export |
| `rejected` | A human excluded the sample from training | Leave excluded, or use **Correct** to reopen it |
| `exported` | Approved ground truth was included in an immutable dataset version | No normal card action remains; inspect the export version |
| `failed` | Processing failed before a reviewable result was created | Diagnose the recorded error |

The main positive-label review flow is:

```text
new
  -> pre_approved or needs_review
  -> approved
  -> exported
```

The correction flow is:

```text
pre_approved or needs_review
  -> in_annotation
  -> reviewed
  -> approved
  -> exported
```

`pre_approved` does not mean fully approved. It only means the model confidence met
`auto_label.auto_accept`; a person must still approve it before export.

### Route filter values

Route explains why the sample is in its current workflow category and, when routing
is not a dry run, which configured directory receives a copy or move. Human actions
can change the route without changing the original prediction.

| Route value | Meaning | Typical Review value |
| --- | --- | --- |
| `pre_approved` | At least one eligible prediction reached `auto_accept` | `pre_approved` |
| `needs_review` | A prediction needs inspection, or a correction is being/saved | `needs_review`, `in_annotation`, or `reviewed` |
| `no_detection` | No eligible suggested box remained after inference | `needs_review` |
| `confirmed_negative` | A human inspected a no-detection image and approved zero boxes | `approved` or later `exported` |
| `approved` | A human approved one or more positive ground-truth boxes | `approved` or later `exported` |
| `rejected` | A human excluded the sample | `rejected` |
| `failed` | Processing or routing failed | `failed` |
| `unrouted` badge | Discovery is complete but no route decision exists yet | Usually `new`; use Route = All because `unrouted` is not a route filter option |

The route may remain `approved` or `confirmed_negative` after the Review badge becomes
`exported`. Route records the sample outcome; Review records that export occurred.

The text beneath the confidence line is the more specific route reason:

| Route reason | Meaning |
| --- | --- |
| `confidence_auto_accept` | Strongest eligible box reached the automatic-accept confidence band |
| `confidence_needs_review` | Eligible boxes exist, but their confidence requires human review |
| `no_valid_prediction` | No model box survived the configured eligibility thresholds |
| `low_confidence_rejected` | The routing rule classified the strongest result below the rejection threshold |
| `human_correction_started` | A person opened the correction workflow |
| `human_modified` | Corrected labels were saved for review |
| `human_approved` | A person approved one or more positive boxes |
| `human_confirmed_negative` | A person approved an empty label set |
| `human_rejected` | A person excluded the sample |
| `processing_failure` | Inference, conversion, persistence, or route handling failed |

### Understanding the screenshot combination

The combination in the screenshot:

```text
completed + needs_review + no_detection
```

means:

1. YOLO finished successfully (`completed`).
2. The pipeline did not find an eligible person box (`no_detection`).
3. The image is waiting for a human decision (`needs_review`).

The card also says `0 predictions`, so in that specific case the model returned no
original detections at all. A `no_detection` card can sometimes show a non-zero
prediction count when detections existed but were removed by configured thresholds.

For each such card:

- **Approve** confirms that zero boxes is correct. It becomes Review `approved` and
  Route `confirmed_negative`, making it an exportable negative example.
- **Correct** opens the editor so you can draw a missed person box. After saving and
  approving, it becomes Review `approved` and Route `approved`.
- **Reject** excludes the image and changes both Review and Route to `rejected`.

### Which cards need attention?

Useful filter combinations are:

| Goal | Processing filter | Review filter | Route filter |
| --- | --- | --- | --- |
| Find images waiting for inference | `pending` | `new` | All |
| Watch the active batch | `processing` | All | All |
| Review normal predictions | `completed` | `needs_review` | `needs_review` |
| Review high-confidence suggestions | `completed` | `pre_approved` | `pre_approved` |
| Check possible false negatives | `completed` | `needs_review` | `no_detection` |
| Continue unfinished corrections | `completed` | `in_annotation` | `needs_review` |
| Approve saved corrections | `completed` | `reviewed` | `needs_review` |
| Check export-ready positives | `completed` | `approved` | `approved` |
| Check export-ready negatives | `completed` | `approved` | `confirmed_negative` |
| Check already exported positives | `completed` | `exported` | `approved` |
| Check already exported negatives | `completed` | `exported` | `confirmed_negative` |
| Check excluded samples | `completed` | `rejected` | `rejected` |
| Diagnose errors | `failed` | `failed` | `failed` |

For the simplest daily review queue, set Processing to `completed`, Review to
`needs_review`, and Route to **All**. Then use the third badge on each card to
distinguish normal predictions from no-detection cases.

### Avoiding common UI errors

- `Cannot change review status from new to approved` means **Approve** was clicked
  before inference finished. Refresh, wait for `completed`, then review the result.
- An empty page usually means the active filters exclude all records. Set every
  filter to **All** and click **Apply filters**.
- `No approved ground-truth labels are available` means **Export approved** was
  clicked before any cards were approved.
- `dry_run: true` still records route names and planned destinations, but it does not
  copy or move source images.
- Old records remain in the configured SQLite database even if `source.root_path` or
  `project.name` changes. Use a separate `storage.database_path` for a completely
  separate project history.

## Remote-server execution

Start the application on the remote server:

```bash
cd /path/to/ingestion_pipeline
/opt/personal/.personal-venv/bin/python main.py
```

From the local computer, forward the UI and an optional separately operated CVAT
service:

```bash
ssh -N \
  -L 5151:127.0.0.1:5151 \
  -L 8080:127.0.0.1:8080 \
  user@server_ip
```

Open locally:

```text
Pipeline UI: http://127.0.0.1:5151
CVAT:        http://127.0.0.1:8080
```

Keep `ui.host` set to `127.0.0.1` for this workflow.

## Auto-labelling workflow

```text
source image
    -> predictions (immutable model output)
    -> suggested_labels (threshold-filtered review copy)
    -> human decision
    -> ground_truth (approved labels)
```

The strongest eligible confidence determines the initial route:

- at or above `auto_accept`: `pre_approved`;
- at or above `review_minimum`: `needs_review`;
- below `reject_below`: excluded from suggestions;
- no eligible prediction: `no_detection`.

`auto_label.class_thresholds` may raise or lower the eligibility threshold for a
specific numeric class ID. Re-running inference creates prediction provenance
without overwriting approved ground truth.

## Routing

Routing is the file-organization step that follows inference or a human review
decision. It records why a sample belongs to a workflow category and determines the
category-specific destination configured under `routing`.

For example, if an image at `data/session_01/frame.jpg` needs review and
`preserve_structure` is enabled, its planned destination is:

```text
var/routes/needs_review/session_01/frame.jpg
```

Routing categories are:

| Route | When it is selected | Intended use |
| --- | --- | --- |
| `pre_approved` | An eligible prediction reaches `auto_accept` | High-confidence suggestions awaiting final approval |
| `needs_review` | A prediction reaches `review_minimum` but not `auto_accept` | Normal human review queue |
| `no_detection` | No eligible prediction remains | Review possible negatives, low-confidence results, or false negatives |
| `confirmed_negative` | A human approves a no-detection sample with empty labels | Training-ready negative examples |
| `approved` | A human approves suggested labels | Approved positive samples |
| `rejected` | A human rejects a sample | Samples excluded from training |
| `failed` | Inference, result conversion, or filesystem processing fails | Samples requiring troubleshooting |

The `operation` section controls what happens to the media:

```yaml
operation:
  mode: "copy"
  dry_run: true
  overwrite: false
  preserve_structure: true
```

- `dry_run: true` only calculates and records the planned destination in SQLite. It
  does not create route directories or change image files.
- `mode: "copy"` keeps the source and copies it when dry-run is disabled.
- `mode: "move"` removes the file from its source location after moving it and should
  only be enabled deliberately.
- `overwrite: false` protects an existing destination file.
- `preserve_structure: true` retains the source-relative folder hierarchy instead of
  flattening every image into one directory.

Routing does not change predictions, create ground truth, assign train/validation/test
splits, or export a training dataset. Those are separate workflow steps. The default
configuration therefore uses dry-run copy routing: you can inspect route decisions in
the UI before allowing any filesystem changes.

### Why confirmed negatives are separate

`no_detection` means only that the model produced no eligible prediction. It might be
a true empty scene, a false negative, an unsupported class, or a thresholded
detection. It is not safe training ground truth yet.

`confirmed_negative` means a human reviewed the image and approved zero boxes. These
samples are useful in detection training because they teach the model about difficult
backgrounds without target objects. Keeping a separate route prevents unreviewed
model misses from silently entering training as negatives. For that reason, bulk
approval never converts `no_detection` into `confirmed_negative`; confirm those cards
individually.

## Human correction workflow

The UI overlays suggested bounding boxes on cached thumbnails. **Approve** copies an
unchanged suggestion into ground truth and records an audit event. **Correct** opens
the full-resolution browser editor for moving, resizing, creating, deleting, and
reclassifying detection boxes. **Reject** records rejection without deleting the
original prediction.

No-detection samples remain review-required. Approving one records empty ground
truth, representing a human-confirmed negative. A suspected false negative should be
opened in **Correct**, given one or more new boxes, and saved. Corrected labels are
stored in `ground_truth`; predictions and suggestions remain unchanged for audit and
comparison.

## Dataset export

Only approved records with stored ground truth are exported. Each export creates a
new immutable directory:

```text
exports/my_dataset_v001/
├── images/
│   ├── train/...
│   ├── val/...
│   └── test/...
├── labels/
│   ├── train/...
│   ├── val/...
│   └── test/...
├── data.yaml
├── manifest.jsonl
└── version.json
```

The directory prefix comes from `export.name_prefix`; each click increments its
version without modifying earlier versions. Train, validation, and test directories
are always created. With at least three independent groups and non-zero ratios, each
split receives a group. With fewer groups, some split directories must remain empty.

Existing split assignments are reused when `split.preserve_existing` is `true`. New
assignments are deterministic from the configured seed and relative parent group,
which keeps all images from a folder or capture group in one split. Group boundaries
can make the final counts approximate rather than exactly match the requested ratios.
Set `split.strategy: "hash"` to treat each unique image as an independent group. The
manifest records source paths, hashes, split, and label counts. `version.json` records
the prefix, parent version, counts, class distribution, time, and export settings.

Export runs in a background thread, so the HTTP request returns immediately and the
review UI remains available. The toolbar button shows `Exporting… completed/total`;
when finished it becomes **Export again** and displays the created path. Processing
cannot start during an active export, and export cannot start during inference.

Media copying uses a bounded configurable worker pool:

```yaml
export:
  root_path: "exports"
  name_prefix: "my_dataset"
  format: "yolo"
  approved_only: true
  copy_media: true
  versioned: true
  copy_workers: 1
  progress_interval: 250
```

Use one copy worker when the source or destination is a rotating HDD. Parallel copies
on one mechanical disk usually increase seeking and can reduce throughput. Start
with four workers when both the source and destination are SSD/NVMe, then compare the
reported rate. The supported range is 1 through 16.

`progress_interval` controls how often export progress is logged and sent to the UI.
Each progress line includes completed and total images, copied MiB, images/second,
MiB/second, and ETA. Split assignments, exported review statuses, and per-item
export audit events are finalized together in one SQLite transaction only after
file creation succeeds.

Example:

```text
[INFO] [EXPORT] Starting export my_dataset_v003 with 12000 items and 1 copy workers
[INFO] [EXPORT] Export progress: completed=250 total=12000 copied=480.2 MiB rate=18.4 images/s throughput=35.3 MiB/s eta=638.6s
[INFO] [EXPORT] Finished export my_dataset_v003 with 12000 items and 23041.7 MiB copied
```

## Training workflow

Point an Ultralytics training command at an exported version:

```bash
/opt/personal/.personal-venv/bin/yolo \
  detect train \
  data=exports/my_dataset_v001/data.yaml \
  model=/path/to/base-model.pt
```

Training execution and model-run comparison are not yet managed by this application.
Exported versions are deliberately immutable inputs for a separate training process.

## Testing and quality

Run all checks with the requested environment:

```bash
/opt/personal/.personal-venv/bin/ruff format --check .
/opt/personal/.personal-venv/bin/ruff check .
/opt/personal/.personal-venv/bin/mypy src
/opt/personal/.personal-venv/bin/python -m pytest
```

The tests use temporary directories and fake model boundaries. They do not require a
GPU or real weights.

## Troubleshooting

**The UI starts but inference fails with missing weights**

Set `model.weights_path` to a readable local weights file. Startup is intentionally
lazy, so this error appears when processing begins.

**A source child is rejected**

Every `source.child_paths` and `source.exclude_paths` entry must be relative and stay
under `source.root_path`. Symlinks are ignored unless `follow_symlinks` is explicitly
enabled, and resolved files must still remain inside the root.

To discover several folders in one run, list each path:

```yaml
source:
  root_path: "/path/to/project"
  child_paths:
    - "data/A"
    - "data/B"
    - "data/C"
```

The folders must exist before clicking **Discover**. Duplicate file content across
the folders is registered only once.

**CUDA inference fails**

Verify the PyTorch build, driver, visible devices, and `model.device`. The pipeline
does not silently change devices. Enable `cpu_fallback` only when a slower retry is
acceptable.

**Items are not copied to route directories**

The default is `operation.dry_run: true`. Set it to `false` only after reviewing the
calculated destinations. Copy remains the safe default.

**Port 5151 is unavailable**

Change `ui.port` in `config.yaml` and update the SSH forwarding command to match.

## Security considerations

- The UI binds to loopback by default and has no built-in authentication or TLS.
- Do not expose the UI or CVAT directly to the internet.
- Use SSH forwarding, firewall restrictions, or an authenticated TLS reverse proxy.
- Keep secrets in environment variables, never `config.yaml`.
- Dataset media, weights, databases, caches, thumbnails, and exports are ignored by
  Git.
- Routing defaults to dry-run copy mode and never deletes source data.
- Moving or overwriting media requires explicit configuration.

## Current limitations

- Detection is the only export-complete task.
- The built-in editor handles detection boxes, not segmentation polygons.
- CVAT synchronization/import is not implemented; browser correction works without
  CVAT.
- FiftyOne exploration is not wired into the first release.
- There is one in-process inference worker. Batches and queues remain bounded.
- Export supports YOLO detection format only.
- Training launch and model comparison are external workflows.
