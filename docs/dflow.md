# Truncated D-Flow refinement

Use the [V2M setup](install.md) and a video of a person moving on flat ground.
Run from the repository root:

```bash
python run_v2m_demo_generation.py assets/example/example.mp4 --refine dflow
```

The example writes two motions under `output/example/`:

- `flowhmr_latest_dflow_origin.npz` contains the initial sample from the refinement run.
- `flowhmr_latest_dflow.npz` contains the refined motion aligned to the estimated floor.

The FBX SDK enables matching FBX exports. A nonzero seed inserts `_seed<N>`
before `_dflow`. Detector and camera comparison files also carry the
`_dflow` suffix for the refined result. Choose one of `--refine dflow` and
`--postprocess` per run. D-Flow uses the V2M model and SMPL-H assets directly.

## Method and limits

This adaptation of [D-Flow (Ben-Hamu et al., ICML 2024)](https://proceedings.mlr.press/v235/ben-hamu24a.html)
optimizes an intermediate motion latent with frozen model weights. At the
default 20 Euler steps, it saves the state after step 16 and runs 16 Adam
iterations through the final four steps. Changing `--steps` scales the
truncation point proportionally. Use at least two steps. CUDA prediction uses
FP16 autocast, so the initial sample can differ from a standalone CLI run.

The objective penalizes sliding, penetration and contact height errors.
Separate heel, forefoot and toe contacts allow toe pivots. Soft constraints
preserve ankle and toe rotations, jump height and head direction. The initial
spine, collar, arm and finger rotations are retained. Clips longer than 540
frames share a floor estimate across overlapping 480-frame windows.

On NVIDIA CUDA, the default dropout-free model uses a CUDA graph for
eight or more refinement iterations. Each window caches the video encoding,
time conditioning and masks separately for each ODE time. With one-way
video conditioning, video queries always see the same keys and values.
Their attention outputs are reused while motion queries still attend to
both streams. Graph setup is part of the cost of each window. Python callers
can pass `config=DFlowConfig(cuda_graph=False)` to `refine_motion` for
eager execution.

Repeated forward and backward passes increase runtime and memory use.
The single-floor assumption can give incorrect contacts on stairs or uneven
terrain. Inspect intentional slides, fast turns and takeoffs alongside the
initial sample. Clips shorter than five frames skip latent optimization.
