<h1 align="center">OilSpill-MWMF Net</h1>

<p align="center">
  <strong>A Multiscale Wavelet Modulation and Fusion Network for<br>
  Marine Oil-Spill Concentration Measurement From Colorimetric Features</strong>
</p>

<p align="center">
  <a href="#mwmf-workflow">Workflow</a> &nbsp;·&nbsp;
  <a href="#mwmf-network">Network</a> &nbsp;·&nbsp;
  <a href="#mwmf-system">Measurement system</a> &nbsp;·&nbsp;
  <a href="#mwmf-start">Getting started</a> &nbsp;·&nbsp;
  <a href="#mwmf-figures">Test figures</a> &nbsp;·&nbsp;
  <a href="#mwmf-analysis">Analysis</a> &nbsp;·&nbsp;
  <a href="#mwmf-video">Video demo</a>
</p>

**OilSpill-MWMF Net** estimates the oil concentration in a water sample from a single RGB image of its *n*-hexane extract. Designed for quantitative measurement in marine oil-spill response, the system reports both the **estimated concentration** and a **sample-specific 95% prediction interval** in mg/L.

The extract’s overall color and subtle local variations in intensity both carry information about oil concentration. The network combines these cues through multiscale wavelet analysis and a vision transformer, then estimates the concentration and both interval bounds in one forward pass.

The **measurement system** combines controlled colorimetric imaging, cloud inference and mobile result management. An industrial camera captures the extract in a quartz cuvette. Operators use **Haitong OSM** to submit the image, review the estimate and interval, and compare stored measurements. The accompanying PyTorch code supports training on paired images and reference measurements, inference on new samples, and interactive analysis of measurement errors.

<a name="mwmf-workflow"></a>

## <img src="assets/workflow.svg" width="26" height="26" align="absmiddle" alt=""> Measurement workflow

![Oil extraction, reference measurement, colorimetric imaging and estimation of oil concentration](assets/measurement_workflow.png)

1. **Sample preparation.** In the laboratory study, crude oil and water were mixed to simulate marine oil spills. After extraction with *n*-hexane and phase separation, the upper organic phase was collected for imaging and reference measurement.
2. **Colorimetric imaging.** An industrial camera recorded the extract in a quartz cuvette under controlled illumination. Fixed exposure, white balance and gain kept the imaging conditions consistent across samples.
3. **Reference measurement.** During dataset construction, each image was paired with a reference concentration obtained from repeated readings on a TD-560 analyzer. Once trained, the network uses the image alone.

### Reading a measurement

Although the camera records the extract, the reported concentration refers to the **original water sample**. The model uses the predicted median as its point estimate and the 2.5th and 97.5th percentiles as the lower and upper bounds.

Two samples with similar estimates can have different interval widths. A wider interval indicates greater predictive uncertainty for that image. Assessing the actual measurement error requires a reference value.

<a name="mwmf-network"></a>

## <img src="assets/network.svg" width="26" height="26" align="absmiddle" alt=""> Network

A single average color can obscure local differences within the cuvette. **OilSpill-MWMF Net** processes the same image along two parallel branches to retain both the overall color response and local variations at different scales and orientations.

![OilSpill-MWMF Net with parallel SwinV2-Tiny and wavelet branches, conditional residual modulation and fusion, and a quantile regression head](assets/framework.png)

- **Global and local features.** [SwinV2-Tiny](models/model.py) extracts global semantic features. The [wavelet branch](models/wavelet.py) uses a two-level Haar decomposition to summarize local responses and their variability. A local mean can be close to zero even when individual responses are strong, so the branch also measures their standard deviation.
- **Conditional residual modulation and fusion.** [Additive residual fusion](models/fusion.py) incorporates multiscale statistics into the semantic features. Conditional channel modulation uses the wavelet statistics of each image to strengthen or attenuate individual channel responses.
- **Statistical anchor-refined quantile (SARQ) regression.** The [SARQ head](models/sarq.py) forms an initial concentration estimate from the modulated features and refines it with the fused representation. Separate lower and upper offsets allow asymmetric intervals while keeping the final estimates nonnegative and ordered.

The [validity-constrained weighted interval score (VC-WIS)](utils/loss.py) trains all three outputs from **one reference concentration per image**. It accounts for median error, interval width and the distance of a reference value beyond either bound.

<a name="mwmf-system"></a>

## <img src="assets/system.svg" width="26" height="26" align="absmiddle" alt=""> Measurement system

The prototype connects a **controlled imaging unit** to a **mobile measurement interface**. An industrial camera with a Sony IMX334 CMOS sensor captures a 1280 × 720 RGB image of the cuvette. The operator selects that image in Haitong OSM and submits it to the cloud server, where OilSpill-MWMF Net performs inference.

![Cuvette holder and industrial camera, with the data flow from image acquisition to cloud inference and mobile display](assets/measurement_system.png)

### Haitong OSM mobile interface

The app presents the concentration and prediction interval together so the operator can review the estimate in context. It stores records locally and synchronizes them with the server for later retrieval and comparison across samples.

![Haitong OSM screens for image selection, concentration measurement and record history](assets/application.png)

<a name="mwmf-start"></a>

## <img src="assets/start.svg" width="26" height="26" align="absmiddle" alt=""> Getting started

Use [train.py](train.py) to fit the model to your own labeled images. With a trained checkpoint, choose [test.py](test.py) to compare measurements with reference values or [predict.py](predict.py) to process unlabeled images.

Run commands from the project root. The examples use the default paths in [config.yaml](config.yaml). Set `data.root` and `output_dir` in that file. For an independent training run, use `--output-dir` to select a fresh directory.

### Install dependencies

The [requirements file](requirements.txt) specifies PyTorch 2.7.0 and torchvision 0.22.0. Use builds compatible with your hardware. Plotly is optional and is only needed for the interactive report.

```bash
python -m pip install -r requirements.txt
```

### Prepare your data

The default data directory contains the images and one CSV file per split.

```text
data/
├── images/
├── train.csv
├── val.csv
└── test.csv
```

Use this header in each CSV, followed by one row per image.

```csv
image_path,concentration_mg_L
```

- **`image_path`** is relative to the data root. For an image at `data/images/sample.png`, enter `images/sample.png`.
- **`concentration_mg_L`** is the finite, nonnegative reference concentration of the water sample in mg/L.

Keep all images of a physical sample in one split. Training reads `train.csv` and `val.csv`. Reserve `test.csv` for evaluation. The [image loader](utils/dataset.py) converts images to RGB and resizes them to 256 × 256 pixels. Keep acquisition conditions consistent between training and inference.

### Train

Adjust `train.epochs` and `train.batch_size` in the configuration. By default, `timm` loads pretrained SwinV2-Tiny weights, downloading them if needed. For offline initialization, set `pretrained.path` to a compatible local `.safetensors` file.

```bash
python train.py
```

A **★ (best)** marker identifies epochs that improve the mean validation VC-WIS. The run directory stores the configuration, checkpoints and training history.

| File in `outputs/` | Purpose |
| --- | --- |
| `best.pt` | Evaluate or predict with the checkpoint that achieved the lowest mean validation VC-WIS. |
| `last.pt` | Resume training from the last completed epoch. |
| `training_log.csv` | Inspect metrics for each epoch. |
| `training_curves.png` | Compare training and validation VC-WIS alongside validation R², RMSE and MAE. |

To pause after one epoch while retaining the planned learning rate schedule, add `--stop-after 1` to the training command. To resume, keep both checkpoints in the same directory. The following command restores the model, optimizer and scheduler from `last.pt`.

```bash
python train.py --resume outputs/last.pt
```

### Evaluate

```bash
python test.py --weights outputs/best.pt
```

By default, evaluation writes three outputs under `outputs/test/`.

| Output | What to inspect |
| --- | --- |
| `metrics.csv` | R², RMSE, MAE and MAPE summarize point estimates. ACC@5% and ACC@10% report tolerance-based accuracy. VC-WIS evaluates the estimate and interval jointly. |
| `predictions.csv` | Each row gives a sample ID, reference concentration, measured concentration and both interval bounds in mg/L. |
| `figures/` | Six independent PNGs show agreement, residuals, prediction intervals and performance across concentration ranges. |

The [metric implementation](utils/metrics.py) applies a minimum absolute tolerance of 0.01 mg/L for both accuracy measures and excludes zero references from MAPE.

Figures default to 900 DPI. Use `--figure-dpi 300` or `--figure-dpi 600` for smaller files, or `--no-figures` to skip PNG export.

### Predict

For a single image, the command prints the concentration and interval in mg/L. For a directory, choose a new CSV filename. The batch output preserves each relative image path alongside `measured_mg_L`, `lower_mg_L` and `upper_mg_L`.

```bash
# Print the concentration and 95% prediction interval for one image
python predict.py --weights outputs/best.pt --image path/to/image.png

# Save the image paths, estimates and interval bounds for a directory of images
python predict.py --weights outputs/best.pt --input path/to/images --output predictions.csv
```

<a name="mwmf-figures"></a>

## <img src="assets/figures.svg" width="26" height="26" align="absmiddle" alt=""> Test figures

Each pair of plots examines the same test samples from two perspectives. All concentrations, residuals and interval bounds are expressed in mg/L.

<p align="center"><strong>Agreement with reference measurements</strong></p>
<p align="center">
  <img width="49%" alt="Regression of measured concentration against reference concentration" src="assets/01_scatter_regression_hd.png">
  <img width="49%" alt="Distribution of signed residuals" src="assets/03_residual_distribution_hd.png">
</p>

The dashed diagonal marks exact agreement. The residual histogram shows how often estimates fall above or below their references and how far the largest errors extend from zero.

<p align="center"><strong>Prediction bands and individual intervals</strong></p>
<p align="center">
  <img width="49%" alt="Concentration estimates with a 95% prediction band" src="assets/02a_confidence_band_sci_hd.png">
  <img width="49%" alt="Sample-specific 95% prediction intervals" src="assets/02b_confidence_errorbar_hd.png">
</p>

The left plot orders samples by reference concentration. The right plot shows each interval separately, making it easier to compare interval widths at similar concentrations.

<p align="center"><strong>Errors and distributions by concentration range</strong></p>
<p align="center">
  <img width="49%" alt="RMSE by concentration range" src="assets/04_rmse_per_level_hd.png">
  <img width="49%" alt="Distribution of measurements within each concentration group" src="assets/05_boxplot_distribution_hd.png">
</p>

Each group spans 10 mg/L of reference concentration. Compare the RMSE bars with the box plots to see how the spread of measured concentrations changes across groups.

<a name="mwmf-analysis"></a>

## <img src="assets/analysis.svg" width="26" height="26" align="absmiddle" alt=""> Interactive sample analysis

A large residual and a wide prediction interval describe different aspects of a measurement. The **residual** compares the estimate with a known reference. The **interval width** describes the uncertainty the model assigns to that image. Use the offline report to examine both for the same sample.

```bash
python -m pip install "plotly>=5"
python test.py --weights outputs/best.pt --interactive --no-figures
```

Open `outputs/test/interactive_report.html` in a browser. Omit `--no-figures` to generate the six static figures in the same run.

- **Measured vs. reference concentration.** Use the color scale to locate large absolute errors. Points above the diagonal indicate overestimation and points below it indicate underestimation.
- **Sample-specific 95% prediction intervals.** Zoom in on a concentration range to compare interval widths for samples with similar reference values.

**Trace a point back to its measurement.** Hover over a point to read its sample ID, signed residual (measured minus reference), absolute error and interval bounds. Find the same ID in `predictions.csv`. IDs follow the row order of `test.csv`, starting with `sample_000001` for the first data row. Keep the matching test file with each report.

<a name="mwmf-video"></a>

## <img src="assets/video.svg" width="26" height="26" align="absmiddle" alt=""> Video demonstration

The demonstration brings the hardware and mobile interface together. Follow the measurement from image acquisition at the cuvette to the concentration estimate and prediction interval in Haitong OSM.

[**▶ Watch the measurement system in operation on YouTube**](https://youtu.be/eS2NebZs1BI)

---

**License**

The [MIT License](LICENSE) applies to the source code and configuration files. Scientific figures, photographs, application screenshots, icons and other visual materials are excluded from the MIT License. Copyright © 2026 Kaili Zhou. All rights reserved for these visual materials.
