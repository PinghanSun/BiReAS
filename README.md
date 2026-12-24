# BiReAS

BiReAS jointly searches local adapter configurations and soft peer connections for continual object detection.

- `joint_full.run_stage` is the Full training entry point for one client stage. It initializes new peer weights on configuration-to-peer handoffs and corrects gain estimates for direct reversals.
- `bireas_search.py` implements the Full search policy, including calibration, reuse, early stopping and staged budgets.
- `softcas/` contains the controller, bidirectional state transfer, detector adapters, training primitives and evaluation code.
- `acdc-01-c1-stage4.pt` contains the ACDC Full deployment for seed 1001, client C1, stage 4, including the eight-class YOLOv8n detector and three peer packages.
- `infer.py` runs CPU inference and returns labels, scores and pixel boxes in the original image.

Install with `pip install -r requirements.txt` and run `python infer.py image.jpg`.
