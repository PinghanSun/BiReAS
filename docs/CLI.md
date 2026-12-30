# Command-line reference

[Project overview](../README.md) · [Data preparation](DATA.md) · [Training and reporting](EXPERIMENTS.md) · [Result tables](../results/)

Run commands from the repository root. Use `-h` or `--help` after a script or subcommand to see its arguments, for example `python bdd100k.py prepare --help`. The table checker `results/verify_tables.py` takes no arguments.

A value in the middle column is the default. Switches marked **Off** take effect when specified. Each section explains when **Conditional** arguments are required. Supply positional arguments in order and separate multiple values with spaces.

[check_environment.py](#environment) · [infer.py](#single-image-inference) · [prepare_source.py](#source-data) · [train_source.py](#source-training) · [prepare_data.py](#four-stage-data) · [train.py](#four-stage-training) · [evaluate.py](#evaluation) · [summarize.py](#four-stage-summary) · [bdd100k.py](#bdd100k) · [jetson.py](#jetson) · [analysis/verify_sensitivity.py](#partition-sensitivity) · [results/verify_tables.py](#result-tables)

## Environment

[check_environment.py](../check_environment.py)

Check the installed packages, CPU operator, detector weights and experiment settings. See [Installation](../README.md#installation).

| Argument | Default or requirement | Usage |
| --- | --- | --- |
| `--reference` | Off | Also check the recorded Windows x86-64 environment with CPython 3.11.9 and CUDA 11.8 wheels. |

## Single-image inference

[infer.py](../infer.py)

Run inference on one image. By default the script loads the bundled YOLOv8n deployment for ACDC, seed 1001, client C1, stage 4. Choose at most one of `--weights` and `--detector`.

| Argument | Default or requirement | Usage |
| --- | --- | --- |
| `image` | Required | Positional path to the input image. |
| `--weights` | Optional | Path to an exported deployment or a source detector such as `best.pt`. |
| `--detector` | `YOLOv8n` | Select a bundled detector. The package includes `YOLOv8n`. For `YOLO11n` or `YOLO26n`, supply your local checkpoint with `--weights` alone. |
| `--confidence` | `0.25` | Detection confidence threshold in `(0, 1]`. |

## Source data

[prepare_source.py](../prepare_source.py)

Prepare `initialization.json` for [source training](INITIALIZATION.md). The source split has 540 training scenes and 60 clear validation scenes. For Cityscapes and Foggy Cityscapes, pass both `--images` and `--annotations`. To generate sample images and labels, use `--example` in their place.

| Argument | Default or requirement | Usage |
| --- | --- | --- |
| `--images` | Conditional | One or more directories containing the clear and foggy training images. |
| `--annotations` | Conditional | One or more COCO JSON files with Cityscapes training annotations. |
| `--output` | Required | New or empty output directory. |
| `--example` | Off | Generate 24 images at 96 × 96 pixels for a workflow check. |

## Source training

[train_source.py](../train_source.py)

Train a source detector on labelled clear and foggy images. Select at most one of `--resume`, `--check` and `--validate-bundled`. The [initialization guide](INITIALIZATION.md) lists the COCO files and recipes.

| Argument | Default or requirement | Usage |
| --- | --- | --- |
| `--data` | Required | Path to `initialization.json` from `prepare_source.py`. |
| `--detector` | `YOLOv8n` | Choose `YOLOv8n`, `YOLO11n` or `YOLO26n`. |
| `--coco` | Conditional | For the Cityscapes and Foggy Cityscapes source split, provide the matching COCO checkpoint for training, `--check` or `--resume`. Omit it for `--validate-bundled`. |
| `--device` | `cpu` | Use `cpu` or a CUDA device such as `cuda:0`. |
| `--threads` | Detector profile | CPU threads. The source profiles use `4` for `YOLOv8n` and `1` for `YOLO11n` and `YOLO26n`. |
| `--output` | Conditional | Use a new or empty directory for training, or the original directory for `--resume`. With `--validate-bundled`, optionally provide a new or empty directory for `source-validation.json`. |
| `--resume` | Off | Resume from the last complete epoch in `last.pt` with the same inputs and settings. |
| `--check` | Off | Check the registry and weight transfer, then run one validation forward pass. |
| `--validate-bundled` | Off | Evaluate the bundled `YOLOv8n` base on clear `SOURCE_VAL` images. |

## Four-stage data

[prepare_data.py](../prepare_data.py)

Build the [training and test registries](DATA.md) in separate directories. For ACDC, ControlledFog and custom splits, supply the image directories with `--images` and the COCO files with `--annotations`. For a local example, replace both options with `--example`. Use `--alpha` or `--uniform` only when allocating custom training data.

| Argument | Default or requirement | Usage |
| --- | --- | --- |
| `--dataset` | `ACDC` | Choose `ACDC` or `ControlledFog`. For BDD100K use `bdd100k.py prepare`. |
| `--seed` | `1001` | Frozen splits use seeds `1001–1005`. A custom seed is an unsigned 32-bit integer. |
| `--part` | `train` | `train` builds the D/V/A registry. `test` builds the independent T registry from the labelled validation split. |
| `--images` | Conditional | One or more directories containing the extracted images. |
| `--annotations` | Conditional | One or more COCO JSON files with bounding box annotations. |
| `--output` | Required | New or empty output directory. |
| `--example` | Off | Generate images and all registries in one step. Keep `--part train` and omit the data inputs and `--custom`. |
| `--custom` | Off | Read `scene_id`, `domain` and `role` from each image record. |
| `--alpha` | `1.0` | Positive, finite concentration for a symmetric Dirichlet allocation. |
| `--uniform` | Off | Set equal class targets for the clients. |

## Four-stage training

[train.py](../train.py)

Train on ACDC or ControlledFog. The registry determines the dataset and seed. For the full command sequence, see [Train and evaluate](../README.md#train-and-evaluate).

| Argument | Default or requirement | Usage |
| --- | --- | --- |
| `--train` | Required | D/V/A registry `train.json` from `prepare_data.py`. |
| `--detector` | `YOLOv8n` | Choose `YOLOv8n`, `YOLO11n` or `YOLO26n`. |
| `--initial` | Conditional | Source detector `best.pt` from `train_source.py`. Required for `YOLO11n` and `YOLO26n`. The bundled base is available for `YOLOv8n`. |
| `--method` | `BiReAS` | Select one of the 21 [method IDs](../README.md#comparisons), including the four baselines and both directional ablations. |
| `--source` | Conditional | Required only for `pFedDIL` on either dataset. Use `work/cf-train/source.json` with 540 clear ControlledFog images for the frozen splits. |
| `--cost-profile` | Optional | Hardware cost JSON for search on research data. Standard runs use the configured estimates. The four detector baselines use their own accounting. |
| `--device` | `cpu` | Use `cpu` or a CUDA device such as `cuda:0`. |
| `--threads` | `2` | CPU threads for PyTorch. Use a positive integer. |
| `--stages` | `4` | Last stage to train, from `1` to `4`. Training starts at stage 1. |
| `--full-budget` | Off | Use the full epoch limits on example data. |
| `--output` | Conditional | Required for training. Use a new or empty directory. Omit for `--check`. |
| `--check` | Off | Check the settings, weights, device and image files, then exit before training. |

## Evaluation

[evaluate.py](../evaluate.py)

Score a saved run or one deployment. Supply at most one of `--run` and `--weights`. Omitting both selects the bundled ACDC deployment. For comparisons, keep the device, batch size and thread count fixed.

| Argument | Default or requirement | Usage |
| --- | --- | --- |
| `--test` | Required | Independent labelled T registry `test.json` for the same dataset. |
| `--run` | Optional | Completed training directory containing `run.json` and the saved stages. |
| `--weights` | Optional | Path to one stage deployment for the test dataset. |
| `--device` | `cpu` | Use `cpu` or a CUDA device such as `cuda:0`. |
| `--batch-size` | `1` | Images per evaluation batch. Use a positive integer. |
| `--threads` | `2` | CPU threads for PyTorch. Use a positive integer. |
| `--output` | Required | New report file ending in `.json`. |

## Four-stage summary

[summarize.py](../summarize.py)

Summarize complete four-stage reports from `evaluate.py --run`. See the [comparison guide](EXPERIMENTS.md#understanding-the-results) for the statistics.

| Argument | Default or requirement | Usage |
| --- | --- | --- |
| `--reports` | Required | One or more four-stage JSON reports. Keep evaluation settings fixed within a comparison. |
| `--expect-seeds` | Optional | One or more seed IDs. Each method in each protocol must cover exactly this set. |
| `--output` | Required | New or empty output directory. |

## BDD100K

[bdd100k.py](../bdd100k.py)

Prepare validation data once. For transfer, use the trained ACDC or ControlledFog model at each stage. For revisits, also prepare the BDD100K training split, train for eight stages and score the saved deployments. See [BDD100K files and commands](DATA.md#bdd100k).

[prepare](#bdd100kpy-prepare) · [train](#bdd100kpy-train) · [transfer](#bdd100kpy-transfer) · [revisit](#bdd100kpy-revisit) · [summarize](#bdd100kpy-summarize)

### bdd100k.py prepare

Create `val.json` first. For a revisit split, use that file to exclude validation images from training.

| Argument | Default or requirement | Usage |
| --- | --- | --- |
| `--root` | Required | Dataset root, e.g. `data/bdd100k`, containing `images/100k/` and `labels/100k/`. |
| `--part` | Required | Choose `val` for the validation registry or `train` for a revisit training registry. |
| `--val` | Conditional | Required with `--part train`. Pass `val.json` from the validation step. |
| `--seed` | `1001` | Training split seed, from `1001` to `1008`. Validation is shared across seeds. |
| `--output` | Required | New or empty output directory. |

### bdd100k.py train

Train `YOLOv8n` for eight stages on the `bdd100k-v1` split. Use a separate output directory for each method and seed.

| Argument | Default or requirement | Usage |
| --- | --- | --- |
| `--train` | Required | Revisit registry `train.json` from `bdd100k.py prepare --part train`. |
| `--method` | `BiReAS` | Choose `BiReAS` or `NoHandoff`. |
| `--cost-profile` | Optional | Hardware cost JSON for the search. Omit to use the estimates in the configuration. |
| `--device` | `cpu` | Use `cpu` or a CUDA device such as `cuda:0`. |
| `--threads` | `2` | CPU threads for PyTorch. Use a positive integer. |
| `--output` | Conditional | Required for training. Use a new or empty directory. Omit for `--check`. |
| `--check` | Off | Check the settings, weights, device and image files, then exit before training. |

### bdd100k.py transfer

Evaluate the four clients after each of four stages on all 10,000 BDD100K validation images.

| Argument | Default or requirement | Usage |
| --- | --- | --- |
| `--run` | Required | Directory of a complete four-stage ACDC or ControlledFog training run. |
| `--val` | Required | Path to the shared `val.json` from `bdd100k.py prepare --part val`. |
| `--device` | `cpu` | Use `cpu` or a CUDA device such as `cuda:0`. |
| `--batch-size` | `1` | Images per evaluation batch. Use a positive integer. |
| `--threads` | `2` | CPU threads for PyTorch. Use a positive integer. |
| `--output` | Required | New report file ending in `.json`. |

### bdd100k.py revisit

After each stage, evaluate each client on every distinct domain it has seen so far.

| Argument | Default or requirement | Usage |
| --- | --- | --- |
| `--run` | Required | Complete eight-stage directory from `bdd100k.py train`. |
| `--val` | Required | Path to the shared `val.json` from `bdd100k.py prepare --part val`. |
| `--device` | `cpu` | Use `cpu` or a CUDA device such as `cuda:0`. |
| `--batch-size` | `1` | Images per evaluation batch. Use a positive integer. |
| `--threads` | `2` | CPU threads for PyTorch. Use a positive integer. |
| `--output` | Required | New report file ending in `.json`. |

### bdd100k.py summarize

Summarize one evaluation protocol at a time. Keep the detector, split, device, batch size and thread count consistent across methods.

| Argument | Default or requirement | Usage |
| --- | --- | --- |
| `--reports` | Required | One or more JSON reports, all from `transfer` or all from `revisit`. |
| `--expect-seeds` | Required | List one or more distinct seeds. Each method must cover exactly these seeds. |
| `--output` | Required | New report file ending in `.json`. |

## Jetson

[jetson.py](../jetson.py)

See the [four-board setup](PROTOCOLS.md#four-jetson-orin-nano-devices) for the cluster file, shared storage and launch sequence. Use `split` for a new allocation, `check` for local validation and `launch` to start the workers. Score both runs with `evaluate.py --run` before calling `summarize`.

[split](#jetsonpy-split) · [check](#jetsonpy-check) · [launch](#jetsonpy-launch) · [worker](#jetsonpy-worker) · [summarize](#jetsonpy-summarize)

### jetson.py split

Create an independent allocation with `α = 1`. The D/V/A roles stay fixed. Store these new splits separately from the archived paper results.

| Argument | Default or requirement | Usage |
| --- | --- | --- |
| `--train` | Required | Frozen ACDC or ControlledFog `train.json`. |
| `--test` | Required | Matching frozen `test.json` for the same dataset. |
| `--seed` | Required | Choose one seed from `1001` to `1008` for each allocation. |
| `--output` | Required | New or empty directory for the paired `train.json` and `test.json`. |

### jetson.py check

Validate cluster settings locally. This step checks addresses and path formats before the SSH launch.

| Argument | Default or requirement | Usage |
| --- | --- | --- |
| `--cluster` | Required | Private cluster file, e.g. `work/cluster.json`, with the four SSH aliases, IPv4 addresses and Linux paths. |

### jetson.py launch

Start one worker on each of four Jetson Orin Nano boards over SSH. Use the same cluster and time limit for a paired comparison.

| Argument | Default or requirement | Usage |
| --- | --- | --- |
| `--cluster` | Required | Private cluster file, e.g. `work/cluster.json`, with the four SSH aliases, IPv4 addresses and Linux paths. |
| `--name` | Required | Unique run name of 1–96 characters. Start with an ASCII letter or digit. The remaining characters may also include `_`, `.` and `-`. |
| `--method` | Required | Choose `BiReAS` or `Serial`. |
| `--limit` | Required | Choose the per-stage search budget, `tight` or `standard`. |
| `--timeout` | `43200` | Overall timeout in seconds for the launch. Use a positive integer. The default is 12 hours. |

### jetson.py worker

Internal entry point. The launcher starts this process over SSH and passes the settings through standard input.

| Argument | Default or requirement | Usage |
| --- | --- | --- |
| `node` | Required | Positional client ID supplied by `launch`, one of `C1`, `C2`, `C3` or `C4`. |

### jetson.py summarize

Pair `BiReAS` and `Serial` by seed, using a single dataset and time limit. Keep the run directories and report files in matching order.

| Argument | Default or requirement | Usage |
| --- | --- | --- |
| `--runs` | Required | Completed run directories, one per method and seed. |
| `--reports` | Required | One JSON report per run from `evaluate.py --run` with `--batch-size 1`. |
| `--expect-seeds` | `1001–1008` | All eight seeds by default. For a subset, supply one or more seed IDs shared by both methods. |
| `--output` | Required | New file for the paired JSON summary. |

## Partition sensitivity

[analysis/verify_sensitivity.py](../analysis/verify_sensitivity.py)

Check the mean, sample standard deviation and change from the default partition using the five per-seed values.

| Argument | Default or requirement | Usage |
| --- | --- | --- |
| `csv_file` | Required | Positional path to the sensitivity table, e.g. `results/Sensitivity.csv`. |

## Result tables

[results/verify_tables.py](../results/verify_tables.py)

Run `python results/verify_tables.py` with no arguments to check the archived [result tables](../results/) and their arithmetic. The script reads the files relative to its own directory.
