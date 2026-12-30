# V2.2 protocols and results

## Training settings

`train.py` reads the dataset and seed from `train.json`. It selects the matching file in `configs/` using `--detector` (default `YOLOv8n`) and applies the method you choose with `--method`. For YOLO11n and YOLO26n, pass your source checkpoint with `--initial`.

ACDC and ControlledFog use four stages, 1280-pixel inputs, batches of four for training and one for evaluation, and seeds 1001–1005 for the frozen splits. Methods with the same architecture share the detector trained on labelled clear and foggy images. For BDD100K, `bdd100k.py train` runs eight stages with YOLOv8n and seeds 1001–1008.

For ACDC seed 1001, follow [Train and evaluate](../README.md#train-and-evaluate) once. Reuse `work/acdc-main` and its report for the comparisons below.

For a second run, set both the training `--output` and evaluation `--run` to `work/acdc-main-2`. Write the evaluation to `work/acdc-main-2.json`, pass that file to `--reports` and choose a fresh summary directory such as `work/acdc-tables-2`.

Each run saves its settings and the SHA-256 hashes of the code, training registry and weights in `run.json`. Use a separate directory for each method and seed. At the end of each stage, the deployment check compares the candidate with the current model on split A and verifies that the candidate meets the device limits.

## Directional handoff ablations

With [ConfigToPeer](../configs/ablations/ConfigToPeer.json), peer collaboration can start from a state found by local configuration search. With [PeerToConfig](../configs/ablations/PeerToConfig.json), local search can start from a state found during collaboration. Both variants keep the same starting state for the stage and allow reuse within each family. Only the direction of transfer between families changes.

For ACDC and ControlledFog, `train.py` combines the selected direction with the matching YOLOv8n, YOLO11n or YOLO26n profile. Keep the detector, source weights, registries, seed, device and budget fixed across BiReAS, NoHandoff and both directions. The commands below use YOLOv8n and ACDC seed 1001.

```sh
python train.py --train work/acdc-train/train.json --method ConfigToPeer --device cuda:0 --output work/acdc-config-to-peer
python train.py --train work/acdc-train/train.json --method PeerToConfig --device cuda:0 --output work/acdc-peer-to-config
```

## Optional hardware measurements

Standard runs use the estimates in the selected configuration. To use costs measured on your device, run `bireas.metering.calibrate_states` on independent data and pass the resulting JSON file to `train.py` or `bdd100k.py train` with `--cost-profile`. The loader checks the runtime, precision, detector, six adapter ports and operator coverage. If you include `feedback_W` and `search_close_W`, supply both values in seconds.

Reports distinguish standard runs from runs that use a specific cost file. The four detector baselines track their own updates and resource use.

## Four Jetson Orin Nano devices

The [Jetson command reference](CLI.md#jetson) lists the arguments for each step. Run `split`, `check` and `launch` from the control host. The launcher starts `worker` on each board. Run `summarize` on the evaluation host after scoring both methods.

Use four 8 GB boards with matching JetPack, PyTorch CUDA builds, Ultralytics 8.4.0, synchronized clocks and identical source trees. Match the project Python dependencies to the JetPack environment. Each board reads its own client images from the same relative registry layout. The launcher uses OpenSSH with preconfigured host keys and noninteractive authentication. Peer TCP exchanges use a fresh token per launch. Use a trusted encrypted private network and restrict the port to the four peers.

Copy `configs/jetson/cluster.example.json` to a private `work/cluster.json`. Enter each board’s SSH alias and reachable IPv4 address. Give absolute Linux paths for `project`, `python`, `train` and `shared`. All boards must mount the same writable POSIX directory with support for atomic renames and exclusive directory creation. The launcher passes settings over SSH on standard input. Restrict access to the shared directory because it contains stage markers, telemetry and checkpoints.

The frozen partitions cover seeds 1001–1005. For an independent eight-seed study, run `split` for every seed 1001–1008 with separate outputs from the same frozen input pair. This keeps D/V/A roles and reassigns scenes at α=1. Point `train` to the new train.json on each board. Use its matching test.json offline. Keep these regenerated partitions separate from the paper archive.

```sh
python jetson.py split --train work/acdc-train/train.json --test work/acdc-test/test.json --seed 1001 --output work/edge-1001
```

For this example, set `train` to the absolute path of `work/edge-1001/train.json` on each board. Use the same cluster file for both methods and give each run a unique name. The optional `cost_profile` field takes the absolute path to the same measurements on all four boards. The `check` command validates local settings before you connect.

```sh
python jetson.py check --cluster work/cluster.json
python jetson.py launch --cluster work/cluster.json --name acdc-main-1001 --method BiReAS --limit tight
python jetson.py launch --cluster work/cluster.json --name acdc-serial-1001 --method Serial --limit tight
```

Each client owns a persistent process and publishes adapter versions over the live peer service. Turns follow C1 through C4 at each stage. The tight and standard search limits are 50 and 70 seconds on ACDC, 165 and 230 on ControlledFog. Fitting and model selection share this time budget. The system measures deployment checks and offline inference separately. The memory limits in `configs/jetson/protocol.json` are configurable engineering defaults for the 8 GB boards.

Each board benchmarks its deployment after every stage with 640-pixel FP32 inputs. Training uses batches of eight and inference processes one image at a time. Each of three sessions starts with 50 warm-up requests followed by 200 timed requests. The timer starts after image decoding and includes preprocessing, transfers, inference and postprocessing. The inputs cycle through local D images. The report averages session medians and P95 values across sessions and clients. RSS gives the peak process memory recorded through each stage.

After completion, mount the shared runs under `work/runs` on the evaluation host. Evaluate both methods with identical settings. The example checks one seed. For the full study pass both runs and matching reports in the same order for all eight seeds, omitting `--expect-seeds`. Keep one dataset and time limit per summary.

```sh
python evaluate.py --run work/runs/acdc-main-1001 --test work/edge-1001/test.json --device cuda:0 --output work/edge-main.json
python evaluate.py --run work/runs/acdc-serial-1001 --test work/edge-1001/test.json --device cuda:0 --output work/edge-serial.json
python jetson.py summarize --runs work/runs/acdc-main-1001 work/runs/acdc-serial-1001 --reports work/edge-main.json work/edge-serial.json --expect-seeds 1001 --output work/edge-pairs.json
```

The optional [TensorRT backend](../bireas/tensorrt_backend.py) builds adapter engines on the target Jetson Orin with TensorRT 8 or 10.

## V2.2 result tables

`results/` contains ten CSV files from manuscript commit `ab359ba`. The derived table `main_map.csv` contains the 30 rows at α=1 from `Sensitivity.csv`. PlotCaps reports results by attempt limit, PlotMAE lists prediction errors and PlotControls gives the three differences plotted in the paper. PlotJetson contains client RSS, per-seed measurements and summaries. PlotS3 covers BDD100K transfer and revisits. Save new measurements under `work/`.

In the archived revisit table, `Strict No-cross` denotes No Handoff (`--method NoHandoff`). The table lists scores for each seed and stage. The data guide describes the independent `bdd100k-v1` split for new runs. The commands below check the archived files against their hashes and recompute the table arithmetic.

```sh
python results/verify_tables.py
python analysis/verify_sensitivity.py results/Sensitivity.csv
```
