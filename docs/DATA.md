# Preparing the detection data

[Project overview](../README.md) · [Training and reporting](EXPERIMENTS.md)

For ACDC and ControlledFog, run `prepare_data.py` twice from the repository root. The first call prepares the official training split for online adaptation. The second builds the independent test registry T from the labelled validation split.

## Expected output

| Input | D for fitting | V for selection | A for deployment checks | Shared T | Extra training pool |
| --- | ---: | ---: | ---: | ---: | ---: |
| ACDC | 1,216 | 192 | 192 | 406 | — |
| ControlledFog | 7,036 | 1,232 | 1,232 | 2,000 | 540 clear images for pFedDIL |

The training directory contains `train.json` and `summary.json`. ControlledFog also includes `source.json`. The test directory contains `test.json` and its own `summary.json`. Check the counts and hashes in both summaries. The registries store local image paths, so keep them with the data and rebuild them if those paths change.

Prepare a training directory for each seed from `1001` to `1005` and a shared test directory for T. Compare methods on the same seed. Each training scene stays with one client and keeps its role (D, V or A) across stages and weather conditions. Only D contributes to gradient updates.

## ACDC

Obtain `rgb_anon_trainvaltest.zip` and `gt_detection_trainval.zip` from [ACDC](https://acdc.vision.ee.ethz.ch/). Extract them below `data/acdc/`. Use the all-weather detection JSON files under `gt_detection/`. The recursive image search expects one copy of each filename across the selected roots.

```sh
python prepare_data.py --dataset ACDC --seed 1001 --part train --images data/acdc/rgb_anon --annotations data/acdc/gt_detection/instancesonly_train_gt_detection.json --output work/acdc-train
python prepare_data.py --dataset ACDC --seed 1001 --part test --images data/acdc/rgb_anon --annotations data/acdc/gt_detection/instancesonly_val_gt_detection.json --output work/acdc-test
```

The 1,600 online images span fog, night, rain and snow. Each client stage contains 76 D, 12 V and 12 A images. The fixed recipe preserves linked scenes, including shared normal-condition references and the two additional identified overlap pairs.

## ControlledFog

Get the clear and foggy RGB archives through the [Cityscapes download portal](https://www.cityscapes-dataset.com/downloads/). Use the corresponding training and validation trees for [Foggy Cityscapes](https://people.ee.ethz.ch/~csakarid/SFSU_synthetic/). Place `leftImg8bit/` and `leftImg8bit_foggy/` under `data/city/`.

For compatible detection boxes use the eight-class [ALDI annotation release](https://github.com/justinkay/aldi/blob/main/docs/DATASETS.md). Put the [training JSON](https://github.com/justinkay/aldi/releases/download/v0.0.1/cityscapes_train_instances.json) and [validation JSON](https://github.com/justinkay/aldi/releases/download/v0.0.1/cityscapes_val_instances.json) under `data/city/annotations/`.

```sh
python prepare_data.py --dataset ControlledFog --seed 1001 --part train --images data/city/leftImg8bit/train data/city/leftImg8bit_foggy/train --annotations data/city/annotations/cityscapes_train_instances.json --output work/cf-train
python prepare_data.py --dataset ControlledFog --seed 1001 --part test --images data/city/leftImg8bit/val data/city/leftImg8bit_foggy/val --annotations data/city/annotations/cityscapes_val_instances.json --output work/cf-test
```

With the clear annotations, the converter expands each `_leftImg8bit.png` entry to three foggy filenames with the same box geometry. Place all four views in the image roots. You can also pass the matching `cityscapes_train_instances_foggyALL.json` or `cityscapes_val_instances_foggyALL.json` after the clear file in the same `--annotations` argument. The fog suffixes use `0.005`, `0.01` and `0.02`.

Of the 2,975 training scenes, 2,375 contribute four views each to online adaptation. The other 600 scenes provide 540 training scenes and 60 validation scenes for the source detector. Each online stage has 440 D images for C1 through C3 and 439 for C4, plus 77 V and 77 A images per client. The test split covers 500 independent scenes in all four visibility conditions.

For pFedDIL on **either** dataset, pass `--source work/cf-train/source.json`. This registry supplies 540 clear source images to the auxiliary domain classifier. The reader checks their identity and separation from online and test scenes.

[prepare_source.py](../prepare_source.py) writes `initialization.json` for the shared eight-class detector. The registry fixes the order of 2,160 labelled training images and 60 clear validation images for [source training](INITIALIZATION.md). The pFedDIL classifier reads `source.json` separately.

## BDD100K

For cross-dataset evaluation, each client runs its detector on the same 10,000 BDD100K validation images after every ACDC or ControlledFog stage. The detector weights stay fixed during evaluation.

The revisit experiment runs entirely on BDD100K. Each client learns four domains in stages 1–4 and revisits them in stages 5–8. The four-stage preparation commands and split counts above apply to ACDC and ControlledFog.

[BDD100K images and annotations](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst)

Use the edition with one JSON file per image. The Detection 2020 download groups annotations by split. For this workflow, choose `bdd100k_labels.zip` and keep the original JSON files unchanged.

Extract `bdd100k_images_100k.zip` into `data/bdd100k/images/` and `bdd100k_labels.zip` into `data/bdd100k/labels/`. Each archive already contains a `100k/` directory. For example, `images/100k/val/c3fd58b6-04bcbef3.jpg` pairs with `labels/100k/val/c3fd58b6-04bcbef3.json` under `data/bdd100k/`.

Transfer uses the 10,000 pairs in `val/`. Revisits also use the 70,000 pairs in `train/`. Each JSON contains `attributes` and a single frame with `frames[0].objects`. The converter maps `bike` to `bicycle` and `motor` to `motorcycle`, skips traffic signs, traffic lights and degenerate boxes, and keeps images with zero target boxes.

The reference `bdd100k_labels.zip` is 189,638,612 bytes. Its SHA-256 is `7f1f9043c70a6ff0788a323cfb914aeced109a37b7150740d670a347c881394a`. To check your copy, run `Get-FileHash -LiteralPath .\bdd100k_labels.zip -Algorithm SHA256` in PowerShell or `sha256sum bdd100k_labels.zip` on Linux from the download directory.

During [BDD100K preparation](CLI.md#bdd100k), the converter checks the image IDs, hashes of the original JSON files and JPG checksums (CRCs) for each split.

For transfer, prepare the validation registry once. Use a complete four-stage run from ACDC or ControlledFog. The report contains one score per client and stage (16 scores).

```sh
python bdd100k.py prepare --root data/bdd100k --part val --output work/bdd-val
python bdd100k.py transfer --run work/acdc-main --val work/bdd-val/val.json --device cuda:0 --output work/acdc-bdd-1001.json
```

New revisit runs use `bdd100k-v1`. The paper’s per-seed and per-stage scores are archived separately in `results/PlotS3/revisits.csv` (V2.2). Night images take precedence over weather labels. The other three groups cover clear or partly cloudy skies, overcast skies and adverse weather (rain, snow or fog). These four domains account for 8,909 validation images. Transfer evaluation also includes the remaining 1,091.

From the 70,000 training images, keep the four domains and exclude duplicate content and validation overlaps. Within each domain, sort by a seeded hash and distribute images cyclically across four clients and two visits. Each client repeats its own seeded order with fresh images. For each visit, V and A each receive one eighth rounded down, with the rest assigned to D. The YOLOv8n configuration uses the shared four-view fitting policy.

```sh
python bdd100k.py prepare --root data/bdd100k --part train --val work/bdd-val/val.json --seed 1001 --output work/bdd-1001
python bdd100k.py train --train work/bdd-1001/train.json --check
python bdd100k.py train --train work/bdd-1001/train.json --method BiReAS --device cuda:0 --output work/bdd-main-1001
python bdd100k.py train --train work/bdd-1001/train.json --method NoHandoff --device cuda:0 --output work/bdd-nh-1001
```

Each run exports 32 deployments. Evaluation scores each distinct domain seen so far, giving 104 scores across eight stages. AF uses positive drops from earlier peaks. BWT measures the change since first acquisition. Both exclude the current domain and start at stage 2.

```sh
python bdd100k.py revisit --run work/bdd-main-1001 --val work/bdd-val/val.json --device cuda:0 --output work/bdd-main-1001.json
python bdd100k.py revisit --run work/bdd-nh-1001 --val work/bdd-val/val.json --device cuda:0 --output work/bdd-nh-1001.json
python bdd100k.py summarize --reports work/bdd-main-1001.json work/bdd-nh-1001.json --expect-seeds 1001 --output work/bdd-pair.json
```

Give each seed its own output paths. Summarize transfer results separately for each source dataset (seeds 1001–1005) and revisit results in a separate report (1001–1008). Supply all report paths and expected seeds. For the revisit summary, average current-domain AP over stages 5–8 within each seed, then compute the paired 95% t interval across seeds. Each difference is BiReAS minus the comparison method.

## How the split is recovered

[Assignment files](../configs/splits/) use compact position codes. The converter sorts image basenames and verifies the count and SHA-256 digest before restoring each scene, role, client and stage. Schedule files preserve the method-specific reading order, the starting training view of each image and the auxiliary source order. Each seed has its own client domain sequence and view origins.

The converter accepts COCO detection JSON with `images`, `categories` and `annotations`. Include every image, including background scenes. Use unique basenames across annotation files and pixel boxes in `[x, y, width, height]` format. The converter maps category names to the following order.

```text
person  rider  car  truck  bus  train  motorcycle  bicycle
```

Use the original image dimensions and filenames from the corresponding annotation release. The converter verifies image dimensions and content, retains crowd and ignore flags for evaluation, and builds normalized training targets from eligible boxes. For a matching basename digest, include the complete split with its original filenames.

## Custom data

For a custom experiment, pass `--custom`. Supply the same COCO structure and add three fields to every entry in `images`.

| Field | Allowed values |
| --- | --- |
| `scene_id` | A stable, nonempty ID shared across all views of a scene and unique to that scene |
| `role` | `D`, `V` or `A` for online data, `T` in a separate test file, or `SOURCE_TRAIN` for a separate clear source pool in ControlledFog training |
| `domain` | ACDC uses `fog`, `night`, `rain`, `snow`. ControlledFog uses `clear`, `0.005`, `0.01`, `0.02` as strings. |

Assign the roles before splitting and keep each scene within one role. Supply at least four independent groups per domain and online role with feasible per-client quotas. Custom data requires explicit rows for every view. The allocator uses whole groups, balanced image quotas and shared symmetric Dirichlet class targets. Use `--uniform` instead of `--alpha` for equal class targets.

```sh
python prepare_data.py --custom --dataset ACDC --part train --seed 1001 --alpha 1.0 --images data/custom/train --annotations data/custom/train.json --output work/custom-train
python prepare_data.py --custom --dataset ACDC --part test --seed 1001 --images data/custom/val --annotations data/custom/val.json --output work/custom-test
```

The alternative partition is recorded in the run manifest and grouped separately in the report. Keep a consistent scene ID across both files. Each held-out domain needs at least one eligible positive object to obtain a defined AP.
