# BiReAS

**Bidirectional State Reuse and Adaptive Action Selection for Decentralized Federated Learning**

In BiReAS, each client can use its locally tuned detector to choose peers, then continue tuning from the model state it obtained through collaboration. Each stage budgets search and fitting together and reserves a separate allowance for release.

On ACDC and ControlledFog, you can run four-stage comparisons of BiReAS, its ablations and four baselines with YOLOv8n, YOLO11n or YOLO26n. The BDD100K experiments measure transfer to a new dataset and performance when clients revisit earlier domains.

## Datasets

| Dataset | Domains or experimental use | Where to obtain the inputs |
| --- | --- | --- |
| ACDC | Fog, night, rain and snow | [ACDC images and object detection labels](https://acdc.vision.ee.ethz.ch/) |
| ControlledFog | Clear and three fog levels at 0.005, 0.01 and 0.02 per metre | [Cityscapes images](https://www.cityscapes-dataset.com/downloads/), [Foggy Cityscapes](https://people.ee.ethz.ch/~csakarid/SFSU_synthetic/) and [ALDI detection annotations](https://github.com/justinkay/aldi/blob/main/docs/DATASETS.md) |
| BDD100K | Cross-dataset evaluation and eight-stage revisits via bdd100k.py | [BDD100K images and annotations](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst) · [File layout](docs/DATA.md#bdd100k) |

Download the images and labels from the links above. The [data guide](docs/DATA.md) gives the filenames, preparation commands and expected counts. For ACDC and ControlledFog, the supplied files restore the splits and sample order for seeds 1001–1005.

On ACDC and ControlledFog, each client visits one domain per stage. The client trains on **D**, selects a model on **V** and checks it for deployment on **A**. Final evaluation uses **T**, the official labelled validation split.

## Model weights

The package includes one checkpoint, a YOLOv8n deployment from ACDC. For YOLO11n or YOLO26n, `train_source.py` produces a local `best.pt`. Pass that file to `train.py --initial` for training or `infer.py --weights` for inference. The JSON files identify the reference checkpoints.

| Detector | Weight preparation | Online profiles |
| --- | --- | --- |
| YOLOv8n | [Selected ACDC deployment with the source detector inside](weights/BiReAS-YOLOv8n-ACDC-s1001-C1-stage4.json) | [ACDC](configs/BiReAS-YOLOv8n-ACDC.json) · [ControlledFog](configs/BiReAS-YOLOv8n-ControlledFog.json) |
| YOLO11n | [Train locally · reference manifest](weights/BiReAS-YOLO11n-SOURCE-supervised.json) | [ACDC](configs/BiReAS-YOLO11n-ACDC.json) · [ControlledFog](configs/BiReAS-YOLO11n-ControlledFog.json) |
| YOLO26n | [Train locally · reference manifest](weights/BiReAS-YOLO26n-SOURCE-supervised.json) | [ACDC](configs/BiReAS-YOLO26n-ACDC.json) · [ControlledFog](configs/BiReAS-YOLO26n-ControlledFog.json) |

To [train a source detector](docs/INITIALIZATION.md), start from the original COCO weights and the labelled clear and foggy scenes.

## Installation

Run the commands from the repository root in a clean Python 3.11 environment. The default device is CPU. For CUDA, install compatible PyTorch and torchvision builds first. The [environment guide](docs/INITIALIZATION.md#environment) also lists the exact versions used on Windows.

```sh
python -m pip install -r requirements.txt
```

You can run `python check_environment.py` to check the dependencies, the bundled YOLOv8n file and the training configurations. It reads the package files without loading a model or opening a dataset.

## Run inference

Replace `image.jpg` with a local image.

```sh
python infer.py image.jpg
python infer.py image.jpg --confidence 0.4
```

Each detection in the JSON output includes a class label, a confidence score and an `xyxy` box in the original image coordinates. The default confidence threshold is 0.25.

The bundled [YOLOv8n deployment](weights/BiReAS-YOLOv8n-ACDC-s1001-C1-stage4.pt) is from client C1 at stage 4 on ACDC (seed 1001). This model had the highest validation score on the current domain across C1’s 12 completed trials at that stage and passed the automated deployment check. Inference combines the detector, local adapters and three peer packages.

## Train and evaluate

Use the [ACDC split for seed 1001](docs/DATA.md#acdc). The optional `--check` command checks the images, weights, device and settings, then exits. The next three commands train the detector, evaluate all four stages and summarize the report. Omit `--device cuda:0` to use the CPU.

```sh
python train.py --train work/acdc-train/train.json --method BiReAS --device cuda:0 --check
python train.py --train work/acdc-train/train.json --method BiReAS --device cuda:0 --output work/acdc-main
python evaluate.py --run work/acdc-main --test work/acdc-test/test.json --device cuda:0 --output work/acdc-main.json
python summarize.py --reports work/acdc-main.json --expect-seeds 1001 --output work/acdc-tables
```

If `work/acdc-main` already contains a complete run, start with `evaluate.py`. If you also have its report (`work/acdc-main.json`), go straight to `summarize.py`. Give each new run and summary a new or empty directory, and write each report to a new file.

[Source training](docs/INITIALIZATION.md) uses 540 labelled Cityscapes scenes at four visibility levels (2,160 images). On 60 separate clear images, validation AP50–95 peaked at epoch 9 for YOLOv8n, epoch 5 for YOLO11n and epoch 3 for YOLO26n. `--initial` selects a locally trained source detector.

`infer.py` loads the stage-4 deployment by default. A new training run starts from the shared source detector for that architecture and initializes fresh local adapters and peer caches. For a single client stage in Python, use `from bireas import run_stage`.

Below, `evaluate.py` scores the bundled deployment on the ACDC test split. `infer.py --weights` runs inference with the C1 checkpoint from your own stage-4 export.

```sh
python evaluate.py --test work/acdc-test/test.json --output work/selected.json
python infer.py image.jpg --weights work/acdc-main/stage-04/C1.pt
```

A single deployment report covers one client across four domains. Paired comparisons require the full four-stage reports. Save each run in its own directory and give each report a distinct filename.

## Comparisons

Choose a method with `train.py --method` using an ID from the table. The [experiment guide](docs/EXPERIMENTS.md) lists the commands, budgets, output files and metric definitions.

| Family | Method IDs |
| --- | --- |
| [Main method](bireas/joint.py) | `BiReAS` |
| [Four detector baselines](configs/baselines/) | `DPFL`, `DCFCL`, `DeModCL`, `pFedDIL` |
| [Mechanism ablations](configs/ablations/) | `NoGain`, `NoHandoff`, `ConfigToPeer`, `PeerToConfig`, `HardSelection`, `NoRefine`, `NASOnly`, `HPOOnly` |
| [Attempt limits](configs/ablations/) | `Cap8`, `Cap12`, `Cap24` with the standard 16-attempt profile as reference |
| [Additional controls](configs/controls/) | `Local`, `LocalSearch`, `Serial`, `FixedCollab`, `RoundRobin` |

For pFedDIL on either dataset, set `--source` to the registry of 540 clear training images from ControlledFog (`work/cf-train/source.json`).

## Reproducing a comparison

Each [detector profile](configs/detectors/) defines six adapter ports and how to read the detector outputs. Each logical training epoch uses one of four views per image. The [view generator](bireas/training_views.py) produces the original image, a geometric transform, a photometric transform and a degraded image on demand. Validation, deployment checks and testing use deterministic preprocessing.

For each architecture, keep the source weights, training and test registries, and seed fixed across methods. Evaluate with the same device, batch size and thread count. The [comparison guide](docs/EXPERIMENTS.md#understanding-the-results) explains the per-seed tables, paired differences and confidence intervals.

[Directional ablations](docs/PROTOCOLS.md#directional-handoff-ablations) · [Workflow checks](docs/WORKFLOW_CHECKS.md) · [V2.2 protocols and Jetson](docs/PROTOCOLS.md) · [Command-line reference](docs/CLI.md) · [Result tables](results/)
