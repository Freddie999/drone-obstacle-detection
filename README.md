# Finding and measuring drone obstacles

Frederick Abalo · AI for Urban Sustainability · December 2026

This project locates structures listed at 30 m or taller in vertical aerial imagery. A Deformable DETR detector proposes candidates across each scene. A ResNet-50 verifier scores two native-resolution crops around each candidate. A logistic model combines their scores. The height estimator uses a clear ground shadow and solar elevation or returns a flagged class-based estimate.

## Start with the results

Open [Evaluation results](notebooks/evaluation-results.ipynb) to inspect the published counts and check the operating target with standard Python. The two [result tables](results/) contain data aggregated from the frozen evaluation runs. The notebook runs without imagery, model weights or a GPU.

| Evaluation at the frozen default threshold | Found | Recall | False positives/km² |
|---|---:|---:|---:|
| Tampa and south Atlanta | 118/129 | 91.5% | 1.40 |
| Memphis, Oklahoma City and Portland | 198/209 | 94.7% | 1.23 |
| Philadelphia, new imagery source | 76/103 | 73.8% | 1.23 |

Philadelphia used city orthophotography at 7.6 cm per pixel, compared with 3–4 cm for earlier tests. The verifier had seen separate Philadelphia sites during training. This test evaluates transfer to a different image source. At the default threshold, the two Nearmap tests met the target by point estimate. Philadelphia fell below the 90% recall target.

## Explore the results in 3D

[Open the 3D explorer](https://freddie999.github.io/portfolio/reports/drone-obstacles/explore/) to fly over the Memphis, Oklahoma City and Portland test, where every scored obstacle stands as a column at its true height. A slider moves the threshold and recalculates recall, false positives per km² and precision. A second view shows every place the system flagged across 91 km² of south-east Atlanta, with my review verdicts and estimated heights. The map uses OpenStreetMap data and no aerial imagery.

The app is one HTML page and two data files in [web/explorer](web/explorer/). To run it locally from the repository root:

```sh
uv run --no-project --python 3.12 python -m http.server 8000 --directory web/explorer
```

Then open http://localhost:8000. [export_web_data.py](training/experiments/website-3d-2026-12-13/export_web_data.py) wrote the data files from the frozen evaluation outputs and checks that the page reproduces the published counts at both thresholds.

## Code and notebooks

| Directory | Contents |
|---|---|
| [notebooks](notebooks/) | The results notebook, the training notebook and the centre-crop correction run that produced the selected detector checkpoint. Colab training notebooks expect the original training bundle and Drive layout described in their setup cells. |
| [training](training/) | Scene preparation, detector training, native-resolution verification, location matching and GeoJSON inference. |
| [training/heights](training/heights/) | Shadow geometry, FAA evaluation, geographic transfer and a synthetic end-to-end height test. |
| [training/experiments](training/experiments/) | Frozen operating settings, verifier inference, and scoring code for validation, the geographic tests and Philadelphia. Dated directories preserve the original scripts’ relative paths. |
| [web/explorer](web/explorer/) | The interactive 3D results map, with the test obstacles, false-positive places, Atlanta review verdicts and heights it draws. |

## Run the synthetic height check

From the repository root, with uv installed:

```sh
uv run --no-project --python 3.12 --with numpy --with scipy --with rasterio --with pyproj --with pillow training/heights/test_estimate_heights.py
```

The test renders synthetic overlapping tiles and checks shadow geometry, height recovery and matching across tile edges.

## Training and inference inputs

The training notebooks use a Colab GPU and the packages in [requirements-colab.txt](training/colab/requirements-colab.txt). The research scripts expect reviewed COCO-style scene manifests, matching imagery and, for inference, detector and verifier checkpoints. Set model paths in a copy of the frozen configuration when using your own trained weights. Historical evaluation scripts expect their original prediction files and review verdicts. The repository distributes source, aggregate results and the point data behind the 3D explorer. Licensed imagery, object-level inventories, model checkpoints, and private annotation exports are separate inputs.

From the training directory, with those inputs available:

```sh
python detect.py TILES_DIR obstacles.geojson --rate 2 --system PATH_TO_CONFIG
python heights/estimate_heights.py obstacles.geojson TILES_DIR heights.geojson
```

Survey capture metadata accompanies the original imagery. Height estimates can fall back to the class prior when a shadow or its capture date is uncertain. Reported locations are candidates for human review.
