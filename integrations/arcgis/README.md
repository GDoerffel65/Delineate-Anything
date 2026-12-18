# DelineateAnything v2 - ArcGIS "Detect Objects Using Deep Learning" adapter 

## License and responsibility

> **Important:** This repository provides enabling/integration code for using the
> Delineate Anything v2 model with ArcGIS Pro. It is not developed, distributed,
> endorsed, or supported by Esri. References to ArcGIS Pro identify the target
> software environment only.

The model project is licensed under the [GNU Affero General Public License v3.0
(AGPL-3.0)](https://github.com/Lavreniuk/Delineate-Anything/blob/main/LICENSE)
and uses [Ultralytics](https://www.ultralytics.com/). Users must install
Ultralytics separately and are solely responsible for reviewing, accepting, and
complying with all applicable licenses and terms, including those of AGPL-3.0,
Ultralytics, the model, the training data, ArcGIS Pro, and any other dependency.
That review must include redistribution, modification, network use, and
commercial-use obligations relevant to the intended deployment. This project
does not provide legal advice or grant rights beyond the licenses of the
respective components.

This adapter has been tested only with **ArcGIS Pro 3.8.1**. Compatibility with
other ArcGIS Pro releases has not been verified.

## Overview

ArcGIS model definition and integration Python code for field boundary detection using the Delineate Anything v2 segmentation model.

`DelineateAnythingv2.emd` loads the `delineate_anything_raster_function` class from
`delineate_anything_raster_function.py`. Inference is implemented in
`delineate_anything_inference.py`; output schema metadata is stored in
`feature_template.json`.

## Installation

1. In ArcGIS Pro, open the "Detect Objects Using Deep Learning" geoprocessing tool.
2. Select `DelineateAnythingv2.emd` in this folder as the model definition.
3. Keep the source files and `models` folder together with the EMD.

The repository does not store the large model checkpoint. On the first run,
the model adapter downloads the checkpoint into
`models/yolov8/DelineateAnythingv2.pt`. The URL is pinned to Hugging Face commit
[`369d0b4c44cf9bec2bd3a27bc81810cadd2c963e`](https://huggingface.co/MykolaL/DelineateAnything/commit/369d0b4c44cf9bec2bd3a27bc81810cadd2c963e),
the commit containing the checkpoint used for the current tested version.
The account running ArcGIS must have internet access, proxy/TLS access to
Hugging Face, and write permission to that folder.

For an offline or controlled environment, disable `ModelAutoDownload` in the
EMD and place the checkpoint at `ModelFile` before running the tool. To adopt a
new model version, test a newer Hugging Face commit, update `ModelDownloadUrl`,
and publish a new release of this adapter.

## Usage

See [`examples/run_arcpy_example.py`](examples/run_arcpy_example.py) for an
ArcPy example. Pass the input and output paths as command-line arguments:

```bash
python examples/run_arcpy_example.py "<input raster>" "<output features>"
```

To build a distributable DLPK from this folder, run:

```bash
python examples/create_dlpk.py
```

The build script downloads the pinned checkpoint when it is absent, creates
`DelineateAnythingv2.zip` in the project root, and renames it to
`DelineateAnythingv2.dlpk`. The package contains the `models` folder, EMD,
top-level Python and JSON files, and this README.

The example uses `arcpy.EnvManager` to apply ArcGIS geoprocessing environments
only while the tool runs:

- `processorType="GPU"` enables GPU processing.
- `gpuId=0` selects the first GPU. To run on CPU, change `processorType` to
  `"CPU"` and `gpuId` to `-1`.
- `--scratch-workspace` optionally overrides ArcGIS's temporary workspace. If it
  is omitted, ArcGIS uses the current project or application configuration.

These are ArcGIS Pro environments, not Python environment variables and not
model parameters. Model settings such as `score_threshold` and `tile_overlap`
are passed separately through the tool's `arguments` parameter.

The parameters for `DetectObjectsUsingDeepLearning` are explained in
[`run_arcpy_example.py`](examples/run_arcpy_example.py) and in the
[ArcGIS Pro Detect Objects Using Deep Learning tool help](https://pro.arcgis.com/en/pro-app/latest/tool-reference/image-analyst/detect-objects-using-deep-learning.htm).

- Input: Georeferenced orthoimagery (RGB raster)
- Output: Field boundary polygons (feature class)

## Parameters

- **score_threshold** (default: 0.15): Confidence threshold for detections (0.0-1.0)
- **nms_threshold** / **YOLO NMS IoU Threshold** (default: 0.5): YOLO's per-tile overlap threshold (0.0-1.0); lower values suppress more detections. This is separate from ArcGIS's optional Non Maximum Suppression.
- **upsample** / **Upsample** (default: False): Enable 2x cubic upsampling for imagery at or above the threshold.
- **upsample_threshold** / **Upsample Threshold (m)** (default: 4): Ground pixel size in metres at which upsampling begins. The mean of the horizontal and vertical ground pixel sizes at the raster centre is used.
- **tile_overlap** / **Tile Overlap** (default: 0.35): Fraction of overlap between model tiles, from 0 to 0.9. Larger values increase processing time.
- **percent_clip_stretch** / **0.5%-99.5% Stretch** (default: False): Apply an additional per-band percentile stretch before inference, excluding black and masked pixels. It is calculated independently for each ArcGIS block, which may cause differences at block boundaries. Leave it off when the input is already suitably stretched.

Upsampling changes the scale presented to the model, not the underlying image detail. It increases processing time. When enabled, the input must have a known spatial reference and cell size. Set `upsample` to False to disable it.

Clear duplicate polygons from different model tiles are removed within each ArcGIS block. A polygon cut at an interior tile edge is removed only when a matching, uncut polygon covers it; unmatched fragments are retained. ArcGIS block boundaries are processed independently, so duplicates or clipped fields can remain across blocks. ArcGIS Non Maximum Suppression can optionally remove additional duplicates.

## Model Info

- Type: YOLOv8 Segmentation
- Input: 512x512 RGB images (ArcGIS takes care of this for you)
- Output: Field Boundary Polygons as detected
- GPU: Recommended (RTX 3500+ Ada or similar)
- CPU: Supported (slower)

## Support

For issues or model updates, see the GitHub repository:
https://github.com/Lavreniuk/Delineate-Anything
