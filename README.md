# rare-sync-lora-pilot

How rarely can LoRA workers average their adapters before quality drops? A small pilot on one GPU: workers are simulated one after another, not run on separate machines.

## Result
Qwen2.5-0.5B-Instruct, LoRA rank 16, product matching on WDC Products (6,000 training pairs, balanced test of 1,000 pairs). Balanced accuracy:

| Run | Sync | Uploads per worker | Seed 0 | Seed 1 | Mean |
|---|---|---:|---:|---:|---:|
| No training | – | – | 0.505 | – | – |
| 1 worker, 3,200 steps | – | – | 0.909 | 0.909 | 0.909 |
| 4 workers × 800 steps | every 200 steps | 4 × 17.6 MB = 70 MB | 0.916 | 0.896 | 0.906 |
| 4 workers × 800 steps | every 50 steps | 16 × 17.6 MB = 282 MB | 0.891 | 0.895 | 0.893 |
| 4 workers, one absent for half the rounds | every 50 steps | 141–282 MB | 0.877 | 0.881 | 0.879 |

`results.json` also has the full, unbalanced test (4,500 pairs), F1 and AUC.

## Limits
- Two seeds, one small model, one dataset. The gaps between trained runs are too small to rank them with confidence.
- There is no run with four workers syncing at every step, so the cost of rare sync against ordinary data-parallel training is not measured. The single worker is a reference with the same number of steps, not that baseline.
- The run with absences also did 12.5 % less training (2,800 steps instead of 3,200), so it mixes two effects.
- One outer learning rate (0.7) and momentum (0.9) for both sync intervals, not tuned.
- Upload sizes are computed from adapter size at 16-bit precision. Nothing was sent over a network.

## Run
Versions used: Python with PyTorch 2.5.1 (CUDA 12.4), transformers 4.48.3.

`python pilot.py` needs a CUDA GPU, PyTorch and internet access; the whole grid took 1 h 33 min on one L4. `PILOT_DRY=1` makes a short check, `PILOT_OUT` sets the output folder. The script downloads WDC Products (80pair) from the University of Mannheim. The data is not included here, and its download page states no licence.

Method: DiLoCo-style, AdamW locally, then an outer SGD step with Nesterov momentum on the averaged adapter change. Code is MIT.
