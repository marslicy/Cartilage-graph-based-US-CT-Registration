---
venue: IROS
year: 2023
repo: marslicy__Cartilage-graph-based-US-CT-Registration
url: https://github.com/marslicy/Cartilage-graph-based-US-CT-Registration
commit: e53996f
paper: Thoracic Cartilage Ultrasound-CT Registration Using Dense Skeleton Graph
languages: Python (Jupyter notebook example)
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.py, docker/phantom.py
base_image: python:3.8-slim-bookworm
gpu_required: "no"
data: synthetic (authors' CT/US point clouds not released; phantom generated in docker/phantom.py)
demo: headless example.ipynb pipeline (template-matching coarse registration, CT and US graph SOM, per-node rigid warp, 20-waypoint transfer) on a synthetic sternum/cartilage phantom with known non-rigid deformation
run_command: docker build -t osrr/marslicy__cartilage-graph-based-us-ct-registration:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/marslicy__cartilage-graph-based-us-ct-registration:demo
result: partial
result_detail: "Synthetic phantom, 3 seeds: segmentation accuracy 0.96-0.99, path error 2.79/2.87/3.54 mm mean (coarse-only 7.32/7.77/5.78 mm), Hausdorff 8.67/9.65/14.63 mm; paper (real data) 2.21±1.11 mm, 9.48±0.27 mm; real data not public"
fixes: Debian bullseye security mirror 404 so base switched to python:3.8-slim-bookworm; headless runner replacing the notebook (Agg backend, outputs to tempfile/DEMO_OUT); synthetic phantom because ./data is not in the repo
image_size: 2.15 GB
build_minutes: 5
work_minutes: 40
date: "2026-12-17"
---

## Summary

The repository is a small pure-Python implementation (no ROS, no neural networks) of the paper's
US-CT non-rigid registration: PCA + rotated-rectangle template matching to find the sternum,
KMeans/flood-fill segmentation of the 2nd-5th costal cartilages, a fixed skeleton graph fitted to
the CT and then the US point cloud with a graph self-organizing map, per-node rigid transforms and
waypoint transfer. The only example (`example.ipynb`) reads `./data/...` point clouds that are not in
the repository, the GitHub repo has no releases or issues pointing to them, and they are patient data.
I containerized the pinned conda environment, wrote a headless runner that executes exactly the
notebook's steps, and built a synthetic phantom (sternum + 4 cartilage pairs, known non-rigid warp,
rigid pose change, noise, 20 intercostal waypoints with ground truth). The pipeline runs end to end
and reduces the waypoint error from 6-8 mm (coarse) to about 3 mm. Result `partial`: the method runs
and behaves as described, but the paper's numbers on five patients cannot be checked without the data.

## Repository

- HEAD `e53996f` ("Update README.md"); files: `segmentation.py`, `registration.py`, `pipeline.py`,
  `utils.py`, `example.ipynb`, `conda-env.yaml` (Python 3.8, numpy 1.24.2, networkx 3.0,
  matplotlib 3.7.1, scikit-learn 1.2.2, scikit-image 0.19.3, open3d 0.17.0).
- No Dockerfile, no tests, no data. The notebook's stored output shows Hausdorff 8.18 mm and path
  error 2.38 ± 1.36 mm for its case.

## Steps

1. Read README, the notebook (cells and stored outputs) and all modules. Checked GitHub (releases,
   issues, other repos of the owner): no data published.
2. `Dockerfile` on `python:3.8-slim-bullseye` failed at `apt-get install`:
   `Err ... bullseye-security ... libglib2.0-0 ... 404 Not Found` (bullseye moved off the mirrors).
   Switched to `python:3.8-slim-bookworm`; pip wheels for all pinned versions exist (scipy pinned to
   1.10.1, not in the conda file). Build ~5 min, image 2.15 GB. Non-root `USER demo` at the end.
3. Wrote `docker/run_demo.py`: the notebook cells in order (`initialization(pcd, 30, 90)` for US and CT,
   `GraphSom` with the same parameters as `cal_ct_graph`/`cal_us_graph` (500x5000 + 3 pretrain epochs
   on CT, 130x3000 on US), `compute_Rt`, `tramsform_pcd`, `transform_points(r=20)`,
   `cal_hausdorff_distance`), matplotlib Agg backend, figures and `result.npz` to `DEMO_OUT` or a
   `tempfile` directory. `DEMO_DATA` accepts the notebook's data layout if someone has it.
4. Wrote `docker/phantom.py`: 30 x 105 mm sternum, 2nd-5th cartilages on both sides (lateral length
   35-58 mm, 10 mm thick, lower ones bent upwards so `classification` can order them), chest
   curvature in z; CT 1.2 pts/mm^2 + 0.3 mm noise; US = independent 0.8 pts/mm^2 sample, warped
   (x*1.10, y*0.94 + 6 sin(x/30), z - 0.003x^2 + 3cos(y/40)), random rotation (±10° tilt, ±25° in-plane)
   and translation (±40 mm), 0.8 mm noise; 20 waypoints between consecutive cartilages mapped with
   the same warp as ground truth.
5. First run with a milder warp (x*1.06) and `DEMO_FAST=1`: PASS, path error 4.09 -> 1.93 mm. Made the
   warp stronger so that the fine step has something to correct, and ran the full-epoch demo for
   seeds 0, 1, 2 (`--cpus=3`, `-e NVIDIA_VISIBLE_DEVICES=void`). The run is deterministic for a
   given seed (seed 0 repeated gives identical numbers).
6. pyflakes on `docker/*.py`: clean. No tracked file modified. No compilation step, so no -j setting
   is needed; all containers ran with `--cpus=3` and `OMP_NUM_THREADS=3`.

## Result

Seed 0 (default `docker run`), ~60 s on 3 CPUs:

```
[demo] input: synthetic phantom (seed 0); CT 8178 points, US 5539 points, 20 waypoints
[demo] coarse registration: 3.4 s
[demo] CT segment labels (1=sternum, 2..5=cartilages): {1: 3939, 2: 792, 3: 999, 4: 1140, 5: 1308}
[demo] US segment labels (1=sternum, 2..5=cartilages): {1: 2694, 2: 518, 3: 667, 4: 735, 5: 925}
[demo] segmentation accuracy vs ground truth: CT 0.986, US 0.981
[demo] path error after coarse registration only: mean 7.32 mm, SD 1.95 mm
[demo] CT graph SOM: 246 nodes, 5000 epochs, 44.2 s
[demo] US graph SOM: 3000 epochs, 7.2 s
[demo] Hausdorff distance: coarse 16.79 mm -> fine 8.67 mm
[demo] path transferring error: mean 2.79 mm, SD 0.73 mm, max 4.71 mm (coarse mean 7.32 mm)
[demo] paper (5 patients): Hausdorff 9.48 +- 0.27 mm, path error 2.21 +- 1.11 mm
[demo] RESULT: PASS
```

| seed | seg. acc. CT / US | path error coarse | path error fine (mean ± SD, max) | Hausdorff coarse -> fine |
|---|---|---|---|---|
| 0 | 0.986 / 0.981 | 7.32 mm | 2.79 ± 0.73 mm, 4.71 | 16.79 -> 8.67 mm |
| 1 | 0.974 / 0.983 | 7.77 mm | 2.87 ± 1.45 mm, 6.00 | 16.02 -> 9.65 mm |
| 2 | 0.975 / 0.964 | 5.78 mm | 3.54 ± 2.21 mm, 8.28 | 17.42 -> 14.63 mm |

PASS criterion: labels 1-5 found in both clouds, segmentation accuracy > 0.9, finite waypoint
errors, fine mean error below the coarse one and below 5 mm.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/marslicy__Cartilage-graph-based-US-CT-Registration.git
cd marslicy__Cartilage-graph-based-US-CT-Registration
docker build -t cartilage-reg .
docker run --rm cartilage-reg                       # seed 0, ~1 min
docker run --rm -e DEMO_SEED=1 cartilage-reg
mkdir -m 777 out && docker run --rm -v "$PWD/out:/out" -e DEMO_OUT=/out cartilage-reg   # coarse.png, fine.png, result.npz
# with the authors' data (if available): <data>/us_pcd.ply, us_pointset.npy, 2/surface.ply, 2/ct_pointset.npy
docker run --rm -v <data>:/data:ro -e DEMO_DATA=/data cartilage-reg
```

## Limitations / notes

- The CT and US point clouds of the five patients are not public, so the paper's tables were not
  reproduced; the phantom numbers only show that the pipeline runs and corrects a known non-rigid
  warp. The phantom is idealised (clean planar bone surfaces, full US coverage, no acoustic shadows).
- The fine-registration error depends on the seed (seed 2: max 8.3 mm, Hausdorff 14.6 mm). The
  Hausdorff function itself is stochastic (random 1600-point subsets).
- Observations on upstream code (not changed): `tramsform_pcd` weights the k nearest nodes with
  `dist / sum(dist)`, i.e. farther nodes get larger weights (inverse-distance weighting was probably
  intended); `segment_3D` casts pixel indices to `int8`, so with the 2 mm pixels used by `initialization`
  clouds wider than about 256 mm (128 pixels) would overflow; `pipeline.matching` calls `exit()` when no local maximum is found;
  `initialization` always calls `vis_pixels` (`plt.show`), which needs a non-interactive backend
  when headless.
- No GPU needed; CPU only.

## Reviewer note (2026-12-17)

Partial is correct: the full notebook pipeline (segmentation, SOM graph fitting, coarse and fine registration) runs end to end, but only on a synthetic sternum/costal-cartilage phantom of our own (docker/phantom.py) with a known deformation, so the waypoint errors (2.79-3.54 mm fine) and Hausdorff distances are our own metrics and cannot be compared with the paper's 2.21±1.11 mm / 9.48±0.27 mm on patient data, which is not in the repository. Verified in the source: registration.py:329 `weights = dist / np.sum(dist)` gives larger weights to farther nodes; segmentation.py:486 casts pixel coordinates to `np.int8`; pipeline.py:149 calls `exit()`.
