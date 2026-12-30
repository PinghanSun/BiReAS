# CPU workflow checks

Run these commands from the repository root after installation. `prepare_data.py --example` generates 96 × 96 images locally, each with one labelled square. The four-stage example takes these images through training, evaluation and reporting. Look for `example=true` in the reports under `work/checks/`. For benchmark data, follow the [data guide](DATA.md).

## Four-stage workflow

```sh
python prepare_data.py --example --dataset ACDC --seed 1001 --output work/checks/demo
python train.py --train work/checks/demo/train.json --check
python train.py --train work/checks/demo/train.json --method BiReAS --output work/checks/main
python evaluate.py --run work/checks/main --test work/checks/demo/test.json --output work/checks/main.json
python summarize.py --reports work/checks/main.json --expect-seeds 1001 --output work/checks/tables
```

The four stages produce 4, 8, 12 and 16 client–domain scores, for 40 in total. The stage summaries are in `work/checks/tables/by_seed.csv`. The detector comparison, baselines and ablation below share this split.

## Supervised initialization

This example trains YOLO11n for two epochs, then loads the resulting checkpoint for one online stage. The summary tables require a complete four-stage run.

```sh
python prepare_source.py --example --output work/checks/source-demo
python train_source.py --data work/checks/source-demo/initialization.json --detector YOLO11n --output work/checks/source-demo-11
python infer.py work/checks/source-demo/images/source-00.png --weights work/checks/source-demo-11/best.pt
python prepare_data.py --example --dataset ACDC --seed 1001 --output work/checks/demo-11
python train.py --train work/checks/demo-11/train.json --detector YOLO11n --initial work/checks/source-demo-11/best.pt --stages 1 --output work/checks/online-demo-11
python evaluate.py --run work/checks/online-demo-11 --test work/checks/demo-11/test.json --output work/checks/online-demo-11.json
```

## Detector comparison

```sh
python prepare_source.py --example --output work/checks/source-26
python train_source.py --data work/checks/source-26/initialization.json --detector YOLO26n --output work/checks/base-26
python train.py --train work/checks/demo/train.json --detector YOLO26n --initial work/checks/base-26/best.pt --method BiReAS --output work/checks/26-main
python train.py --train work/checks/demo/train.json --detector YOLO26n --initial work/checks/base-26/best.pt --method DCFCL --output work/checks/26-dcfcl
python evaluate.py --run work/checks/26-main --test work/checks/demo/test.json --device cpu --threads 2 --batch-size 1 --output work/checks/26-main.json
python evaluate.py --run work/checks/26-dcfcl --test work/checks/demo/test.json --device cpu --threads 2 --batch-size 1 --output work/checks/26-dcfcl.json
python summarize.py --reports work/checks/26-main.json work/checks/26-dcfcl.json --expect-seeds 1001 --output work/checks/26-comparison
```

## Four baselines

```sh
python train.py --train work/checks/demo/train.json --method DPFL --output work/checks/dpfl
python train.py --train work/checks/demo/train.json --method DCFCL --output work/checks/dcfcl
python train.py --train work/checks/demo/train.json --method DeModCL --output work/checks/demodcl
python train.py --train work/checks/demo/train.json --method pFedDIL --source work/checks/demo/source.json --output work/checks/pfeddil
```

```sh
python evaluate.py --run work/checks/dpfl --test work/checks/demo/test.json --output work/checks/dpfl.json
python evaluate.py --run work/checks/dcfcl --test work/checks/demo/test.json --output work/checks/dcfcl.json
python evaluate.py --run work/checks/demodcl --test work/checks/demo/test.json --output work/checks/demodcl.json
python evaluate.py --run work/checks/pfeddil --test work/checks/demo/test.json --output work/checks/pfeddil.json
python summarize.py --reports work/checks/main.json work/checks/dpfl.json work/checks/dcfcl.json work/checks/demodcl.json work/checks/pfeddil.json --expect-seeds 1001 --output work/checks/comparison
```

## Ablation

```sh
python train.py --train work/checks/demo/train.json --method NoHandoff --output work/checks/no-handoff
python evaluate.py --run work/checks/no-handoff --test work/checks/demo/test.json --output work/checks/no-handoff.json
python summarize.py --reports work/checks/main.json work/checks/no-handoff.json --expect-seeds 1001 --output work/checks/handoff-tables
```

## Training budget

The default `--example` profile uses 96-pixel inputs, four logical epochs and up to four attempts. For attempt-limit comparisons, pass `--full-budget` to the reference run. `Cap8`, `Cap12` and `Cap24` retain the 100-epoch ceiling and their respective attempt limits. With either schedule, BiReAS runs two warm-up passes, times the next two inference passes and records peak memory use for the process. The summary groups example reports separately. For DCFCL, the stage budget caps local steps per round.
