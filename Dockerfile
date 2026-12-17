# Thoracic Cartilage Ultrasound-CT Registration Using Dense Skeleton Graph (IROS 2023)
# Python 3.8 environment pinned to conda-env.yaml (numpy 1.24.2, networkx 3.0, matplotlib 3.7.1,
# scikit-learn 1.2.2, scikit-image 0.19.3, open3d 0.17.0). CPU only, headless.
#
# Build:   docker build -t cartilage-reg .
#
# Run the demo (synthetic sternum/cartilage phantom; CT -> deformed, noisy "US" copy;
# runs the notebook pipeline: template-matching coarse registration, graph SOM on CT and US,
# per-node rigid transforms, waypoint transfer; prints Hausdorff distance and path error):
#          docker run --rm cartilage-reg
#          docker run --rm -e DEMO_SEED=3 -v "$PWD/out:/out" -e DEMO_OUT=/out cartilage-reg
#
# Run on the authors' data layout used by example.ipynb (not public):
#          docker run --rm -v /path/to/data:/data:ro -e DEMO_DATA=/data cartilage-reg
#          (expects us_pcd.ply, us_pointset.npy, <case>/surface.ply, <case>/ct_pointset.npy;
#           DEMO_CT_CASE selects <case>, default 2)
#
# Faster smoke run (fewer SOM epochs):  docker run --rm -e DEMO_FAST=1 cartilage-reg

FROM python:3.8-slim-bookworm

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=3

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 libgl1 libglib2.0-0 libusb-1.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install \
        numpy==1.24.2 networkx==3.0 matplotlib==3.7.1 scikit-learn==1.2.2 \
        scikit-image==0.19.3 scipy==1.10.1 open3d==0.17.0

WORKDIR /app
COPY *.py /app/
COPY docker/ /app/docker/

RUN useradd --create-home --uid 1000 demo
USER demo

CMD ["python3", "/app/docker/run_demo.py"]
