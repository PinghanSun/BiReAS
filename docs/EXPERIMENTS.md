# Comparing methods

[Project overview](../README.md) · [Data preparation](DATA.md)

## Choose a detector

`train.py` defaults to `--detector YOLOv8n`. To switch detectors, pass `--detector YOLO11n --initial work/base-11/best.pt` or `--detector YOLO26n --initial work/base-26/best.pt` after [supervised initialization](INITIALIZATION.md). All three architectures read the same training registry. These options apply to BiReAS, baselines, ablations and controls on both datasets. When you supply a baseline with a different source detector, it saves a verified copy as `initial.pt` in the run directory.

The command-line name is `--method BiReAS` and the Python package is `bireas`. The examples below cover four stages on ACDC and ControlledFog. For BDD100K transfer and revisits, see the data guide.

## Run the four baselines

Use the ACDC split for seed `1001` and the YOLOv8n report `work/acdc-main.json` from the project overview. For pFedDIL, prepare `work/cf-train/source.json` from the 540 clear ControlledFog training scenes. This auxiliary pool is separate from the detector initialization registry.

```sh
python train.py --train work/acdc-train/train.json --method DPFL --device cuda:0 --output work/acdc-dpfl
python train.py --train work/acdc-train/train.json --method DCFCL --device cuda:0 --output work/acdc-dcfcl
python train.py --train work/acdc-train/train.json --method DeModCL --device cuda:0 --output work/acdc-demodcl
python train.py --train work/acdc-train/train.json --method pFedDIL --source work/cf-train/source.json --device cuda:0 --output work/acdc-pfeddil
```

Evaluate all four runs on the same test split and compare them with BiReAS. Use separate output paths for each detector and seed.

```sh
python evaluate.py --run work/acdc-dpfl --test work/acdc-test/test.json --device cuda:0 --output work/acdc-dpfl.json
python evaluate.py --run work/acdc-dcfcl --test work/acdc-test/test.json --device cuda:0 --output work/acdc-dcfcl.json
python evaluate.py --run work/acdc-demodcl --test work/acdc-test/test.json --device cuda:0 --output work/acdc-demodcl.json
python evaluate.py --run work/acdc-pfeddil --test work/acdc-test/test.json --device cuda:0 --output work/acdc-pfeddil.json
python summarize.py --reports work/acdc-main.json work/acdc-dpfl.json work/acdc-dcfcl.json work/acdc-demodcl.json work/acdc-pfeddil.json --expect-seeds 1001 --output work/acdc-comparison
```

## Training protocol

The training registry sets the dataset, split seed and each client's domain order. On one host, clients take turns from C1 to C4 at each stage. C2 can already use a package that C1 published earlier in the same stage. Each client carries its local deployment, release history, peer cache, serving ledger and evaluation cache into the next stage. Search and release budgets reset at each stage.

The full configuration takes 1,280 × 1,280 inputs in batches of four. Each client can fit for up to 100 logical epochs per stage. Standard search begins with one evaluation and allows up to 16 attempts. A local action can use up to eight epochs and a receiving action up to four. The stage ledger records the work each attempt consumes.

Each logical epoch presents one view of each D image. The cycle runs through the original, geometric, photometric and degraded views. The split seed and saved starting index determine where each image enters the cycle. The transformation parameters stay fixed for that image across visits. The supplied schedules preserve each method’s sample order.

The geometric variant rotates by −5° or +5° and flips horizontally with probability 0.5. The same transform maps the boxes before resizing. The photometric variant uses brightness and contrast factors from 0.8 to 1.2 and saturation from 0.9 to 1.1. The degraded variant applies Gaussian blur (sigma 0.3–1.0 pixels) or Gaussian noise (standard deviation 0.005–0.02) with equal probability. Photometric and degradation operations act on resized float32 RGB pixels before padding. V, A, T and auxiliary images use deterministic preprocessing.

Reports identify the four-view cycle as `formal_four_v1`. The summary script groups results by view policy. Each image’s transformation parameters depend on seed 1219, the image digest, the reference annotation digest and the normalized targets.

The four [baselines](../configs/baselines/) and BiReAS start from the same detector and share the training records and stage budget. Each baseline updates its detector according to its own algorithm. BiReAS keeps the detector frozen. The selected action determines whether to update the local adapters, the mixing logits or both. The logs separate per-client optimizer updates and sample visits from search attempts.

| Detector adaptation | Budget handling |
| --- | --- |
| [DPFL](../configs/baselines/DPFL.json) | The first-stage pretraining update counts toward the total. Subsequent rounds use one local step. |
| [DCFCL](../configs/baselines/DCFCL.json) | Each research round uses 100 local steps. Earlier-stage teachers are carried forward. |
| [DeModCL](../configs/baselines/DeModCL.json) | Each local or fine-tuning path uses one stage allowance. DeModCL estimates fitting costs on separate model copies using first-stage training data from D. Socket transfers within the same host provide bandwidth estimates. The run records calibration costs separately. |
| [pFedDIL](../configs/baselines/pFedDIL.json) | Each round uses one local step. A separate pool of clear source images supports the auxiliary domain classifier. |

## Ablations and controls

To isolate the effect of passing state between local search and peer collaboration, compare BiReAS with `NoHandoff` on the same data, seed and device. The method ID is the configuration filename without the extension.

```sh
python train.py --train work/acdc-train/train.json --method NoHandoff --device cuda:0 --output work/acdc-no-handoff
python evaluate.py --run work/acdc-no-handoff --test work/acdc-test/test.json --device cuda:0 --output work/acdc-no-handoff.json
python summarize.py --reports work/acdc-main.json work/acdc-no-handoff.json --expect-seeds 1001 --output work/acdc-handoff-tables
```

| [Ablation](../configs/ablations/) | Change from the standard method |
| --- | --- |
| `NoGain` | Set predicted gain to zero when ranking proposals and checking for a plateau. |
| `NoHandoff` | Keep state reuse within each action family. |
| `ConfigToPeer` | Allow collaboration to reuse a state from local configuration search. Local search draws from its own family and the stage entry. |
| `PeerToConfig` | Allow local configuration search to reuse a state from collaboration. Collaboration draws from its own family and the stage entry. |
| `HardSelection` | Use discrete receiving choices. |
| `NoRefine` | Evaluate the initial proposal tiers with refinement turned off. |
| `NASOnly` | Search structure with fixed fitting hyperparameters. |
| `HPOOnly` | Search fitting hyperparameters with a fixed structure. |
| `Cap8`, `Cap12`, `Cap24` | Change the search attempt ceiling while retaining the fitting budget. |

The [controls](../configs/controls/) provide fixed local fitting (`Local`), local structure and hyperparameter search (`LocalSearch`), sequential configuration and collaboration phases (`Serial`), collaboration with a fixed local configuration (`FixedCollab`) and round-robin scheduling (`RoundRobin`).

## Inspect a run

- `train.py --check` verifies the registries, image hashes, architecture, device and configuration before training. `--threads` sets the PyTorch CPU thread count. Choose `--stages 1` through `--stages 4` to run the corresponding prefix of the four-stage sequence.
- `run.json` records configuration, detector, method, domain order, starting weight digest, requested stages, status and file hashes. `excluded.json` holds hashed scene and image identifiers to verify train/test separation.
- Each `stage-01/` through `stage-04/` contains BiReAS client deployments (`C1.pt` through `C4.pt`) and per-client logs, or a baseline `clients.pt` and `budget.json`. DeModCL also writes `calibration.json`. Keep these files with `run.json` and use one output directory per run.
- Evaluation verifies the stage sequence, file hashes, detector, client context and split separation. Defaults are `--device cpu --batch-size 1 --threads 2`. For one deployment, select its independently prepared T registry. Use `infer.py` for source predictions and `train_source.py --validate-bundled` for YOLOv8n source validation.

## Understanding the results

The evaluator scores each client on the current domain and all previously seen domains. The four stages contribute 4, 8, 12 and 16 scores. All detectors use a confidence threshold of 0.001 and a limit of 300 detections per image. YOLOv8n and YOLO11n apply class-aware NMS at IoU 0.7. YOLO26n uses its native one-to-one detections with positive width and height. The [box evaluator](../bireas/coco_evaluation.py) uses up to 100 detections per image and class, 101 recall points and IoU thresholds from 0.50 to 0.95 in steps of 0.05. Reports store AP50, AP75 and AP50_95 as fractions. The mean includes classes with eligible ground truth. Each domain needs at least one eligible positive object.

`summarize.py` expects 40 distinct client–stage–domain scores from the four stages on T. Methods paired on a seed must share the training and test registries and the clients’ domain orders. Reports are grouped by dataset, detector, partition, example flag, base model, image size, epoch budget, training batch size, view policy and `protocol_id`.

Use matching `evaluation_device`, `evaluation_batch_size` and `evaluation_threads` across methods and seeds in each protocol. The script checks that all three fields are present, valid and consistent before creating tables. It records them in each CSV and in `protocols.json`. Device labels such as `cpu` and `cuda:0` identify the runtime. For multi-machine studies, record the hardware model alongside these labels.

| Output | How to read it |
| --- | --- |
| `by_seed.csv` | One row per method, seed and stage. AP columns use percent. Forgetting and backward transfer use percentage points. |
| `summary.csv` | Mean, sample standard deviation when defined, number of seeds and their IDs, by stage and metric. |
| `paired.csv` | Paired differences (BiReAS minus the comparator) on common seeds. Higher AP and backward transfer and lower forgetting indicate stronger performance. |
| `protocols.json` | The exact grouping fields for each protocol ID. |

For the seen-domain score, first average over the domains each client has visited, then average the four client means. The lowest client mean is the worst-client score. Current and past scores describe the latest domain and earlier domains. From stage 2 onward, average forgetting (AF) measures the mean of `max(0, best earlier AP − current AP)` on past domains. Backward transfer (BWT) measures the change from the AP recorded when each past domain was first learned. Both metrics use AP50_95.

Add `--expect-seeds 1001 1002 1003 1004 1005` to verify all five seeds for every method and protocol. Each paired seed contributes one difference. With at least two pairs and positive sample variance, the script also reports a two-sided paired t test and a marginal 95% interval. It enumerates the two-sided sign-flip test for 2–16 pairs. The reported p-values are per comparison.

From the repository root, run `python analysis/verify_sensitivity.py results/Sensitivity.csv` to verify the means, sample standard deviations and changes from the default partition in the supplied table.
