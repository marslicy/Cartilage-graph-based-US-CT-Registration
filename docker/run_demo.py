"""Headless version of example.ipynb.

Runs the full pipeline of the paper (template-matching coarse registration, graph SOM on the CT
and US point clouds, per-node rigid transforms, waypoint transfer) and prints the notebook's two
metrics: Hausdorff distance and path transferring error.

Input: the synthetic phantom of docker/phantom.py (default) or, with DEMO_DATA=<dir>, the data
layout used by example.ipynb. Environment variables:
  DEMO_DATA     directory with us_pcd.ply, us_pointset.npy, <case>/surface.ply, <case>/ct_pointset.npy
  DEMO_CT_CASE  CT case sub-directory in DEMO_DATA (default "2", as in the notebook)
  DEMO_SEED     random seed (default 0)
  DEMO_FAST     "1" runs the SOMs with 1/10 of the epochs (smoke test)
  DEMO_OUT      output directory (default: a new temporary directory)
"""

import os
import sys
import tempfile
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from pipeline import initialization, compute_Rt  # noqa: E402
from registration import GraphSom, build_graph, tramsform_pcd, transform_points  # noqa: E402
from utils import cal_hausdorff_distance  # noqa: E402

warnings.filterwarnings("ignore")


def load_real(data_dir, case):
    import open3d as o3d

    us_pcd = np.asarray(o3d.io.read_point_cloud(os.path.join(data_dir, "us_pcd.ply")).points)
    us_pointset = np.load(os.path.join(data_dir, "us_pointset.npy"))
    ct_pcd = np.asarray(o3d.io.read_point_cloud(os.path.join(data_dir, case, "surface.ply")).points)
    ct_pointset = np.load(os.path.join(data_dir, case, "ct_pointset.npy"))
    return {"ct_pcd": ct_pcd, "us_pcd": us_pcd, "ct_pointset": ct_pointset, "us_pointset": us_pointset}


def label_accuracy(pred, gt):
    return float(np.mean(pred == gt))


def scatter(path, clouds, sizes, title):
    plt.figure(figsize=(7, 6))
    for pcd, s, name in zip(clouds, sizes, ("US", "CT", "US waypoints", "CT waypoints")):
        plt.scatter(pcd[:, 0], pcd[:, 1], s=s, linewidths=0, marker=".", label=name)
    plt.legend(markerscale=4)
    plt.axis("equal")
    plt.title(title)
    plt.savefig(path, dpi=120)
    plt.close("all")


def main():
    seed = int(os.environ.get("DEMO_SEED", "0"))
    fast = os.environ.get("DEMO_FAST", "0") == "1"
    out_dir = os.environ.get("DEMO_OUT") or tempfile.mkdtemp(prefix="cartilage_demo_")
    os.makedirs(out_dir, exist_ok=True)
    np.random.seed(seed)  # SOM batches and KMeans use the global NumPy RNG

    data_dir = os.environ.get("DEMO_DATA")
    if data_dir:
        case = load_real(data_dir, os.environ.get("DEMO_CT_CASE", "2"))
        source = "data " + data_dir
    else:
        from phantom import make_case

        case = make_case(seed)
        source = "synthetic phantom (seed %d)" % seed
    us_pcd, ct_pcd = case["us_pcd"], case["ct_pcd"]
    us_pointset, ct_pointset = case["us_pointset"], case["ct_pointset"]
    print("[demo] input: %s; CT %d points, US %d points, %d waypoints"
          % (source, len(ct_pcd), len(us_pcd), len(ct_pointset)))

    # ---- coarse registration (template matching, segmentation, classification)
    t0 = time.time()
    labels_us, axises3D_us, translation_us = initialization(us_pcd, 30, 90)
    labels_ct, axises3D_ct, translation_ct = initialization(ct_pcd, 30, 90)
    plt.close("all")
    print("[demo] coarse registration: %.1f s" % (time.time() - t0))
    for name, lab in (("CT", labels_ct), ("US", labels_us)):
        counts = {int(k): int(v) for k, v in zip(*np.unique(lab, return_counts=True))}
        print("[demo] %s segment labels (1=sternum, 2..5=cartilages): %s" % (name, counts))
    seg_ok = all(set(range(1, 6)) <= set(np.unique(lab).tolist()) for lab in (labels_ct, labels_us))
    if "ct_labels" in case:
        acc_ct = label_accuracy(labels_ct, case["ct_labels"])
        acc_us = label_accuracy(labels_us, case["us_labels"])
        print("[demo] segmentation accuracy vs ground truth: CT %.3f, US %.3f" % (acc_ct, acc_us))
        seg_ok = seg_ok and min(acc_ct, acc_us) > 0.9

    us_pcd_init = (axises3D_us @ (us_pcd + translation_us).T).T
    us_pointset_init = (axises3D_us @ (us_pointset + translation_us).T).T
    ct_pcd_init = (axises3D_ct @ (ct_pcd + translation_ct).T).T
    ct_pointset_init = (axises3D_ct @ (ct_pointset + translation_ct).T).T
    coarse_err = np.linalg.norm(us_pointset_init - ct_pointset_init, axis=1)
    print("[demo] path error after coarse registration only: mean %.2f mm, SD %.2f mm"
          % (coarse_err.mean(), coarse_err.std()))
    scatter(os.path.join(out_dir, "coarse.png"),
            [us_pcd_init, ct_pcd_init, us_pointset_init, ct_pointset_init], [1, 0.5, 50, 50],
            "after coarse registration")

    # ---- fine registration (graph SOM on CT, then on US), as pipeline.cal_ct_graph/cal_us_graph
    scale = 10 if fast else 1
    t0 = time.time()
    som_ct = GraphSom(ct_pcd_init, build_graph(ct_pcd_init[labels_ct == 1]),
                      batch_size=500, epochs=5000 // scale, radius=5)
    som_ct.train_som(pretrain=3)
    graph_ct = som_ct.graph
    print("[demo] CT graph SOM: %d nodes, %d epochs, %.1f s"
          % (graph_ct.number_of_nodes(), 5000 // scale, time.time() - t0))
    t0 = time.time()
    som_us = GraphSom(us_pcd_init, graph_ct.copy(), batch_size=130, epochs=3000 // scale, radius=5)
    som_us.train_som()
    graph_us = som_us.graph
    print("[demo] US graph SOM: %d epochs, %.1f s" % (3000 // scale, time.time() - t0))

    graph_ct = compute_Rt(graph_ct, graph_us, 3)
    ct_pcd_trans = tramsform_pcd(ct_pcd_init, graph_ct, 3)
    ct_pointset_trans = transform_points(ct_pointset_init, ct_pcd_init, ct_pcd_trans, r=20)
    scatter(os.path.join(out_dir, "fine.png"),
            [us_pcd_init, ct_pcd_trans, us_pointset_init, ct_pointset_trans], [1, 0.5, 50, 50],
            "after graph-based non-rigid registration")
    np.savez(os.path.join(out_dir, "result.npz"), us_pcd_init=us_pcd_init, ct_pcd_trans=ct_pcd_trans,
             us_pointset_init=us_pointset_init, ct_pointset_trans=ct_pointset_trans)

    hd_coarse = cal_hausdorff_distance(us_pcd_init, ct_pcd_init).max()
    hd = cal_hausdorff_distance(us_pcd_init, ct_pcd_trans).max()
    err = np.linalg.norm(us_pointset_init - ct_pointset_trans, axis=1)
    print("[demo] Hausdorff distance: coarse %.2f mm -> fine %.2f mm" % (hd_coarse, hd))
    print("[demo] path transferring error: mean %.2f mm, SD %.2f mm, max %.2f mm (coarse mean %.2f mm)"
          % (err.mean(), err.std(), err.max(), coarse_err.mean()))
    print("[demo] paper (5 patients): Hausdorff 9.48 +- 0.27 mm, path error 2.21 +- 1.11 mm")
    print("[demo] outputs in %s" % out_dir)

    ok = seg_ok and np.isfinite(err).all() and err.mean() < coarse_err.mean() and err.mean() < 5.0
    print("[demo] RESULT: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
