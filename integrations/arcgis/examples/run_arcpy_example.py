"""Run Delineate Anything v2 with the ArcGIS Pro Deep Learning toolbox."""

import argparse
from pathlib import Path

import arcpy


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_DEFINITION = PROJECT_DIR / "DelineateAnythingv2.emd"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_raster", help="Path to the input RGB raster")
    parser.add_argument("output_features", help="Path for the output features")
    parser.add_argument(
        "--scratch-workspace",
        help="Optional ArcGIS scratch workspace; omit to use the current environment",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # These are ArcGIS geoprocessing environments, provided by arcpy.EnvManager.
    # gpuId selects GPU 0; processorType enables GPU execution for this tool run.
    environment = {
        "gpuId": 0,
        "processorType": "GPU",
    }

    # scratchWorkspace is optional. If omitted, ArcGIS uses the scratch workspace
    # configured in the current project or in the user's ArcGIS environment.
    if args.scratch_workspace:
        environment["scratchWorkspace"] = args.scratch_workspace

    with arcpy.EnvManager(**environment):
        arcpy.ia.DetectObjectsUsingDeepLearning(
            # RGB raster, image service, or other raster input to classify.
            in_raster=args.input_raster,
            # Output feature class receiving the detected field polygons.
            out_detected_objects=args.output_features,
            # EMD that identifies the weights and Python Raster Function.
            in_model_definition=str(MODEL_DEFINITION),
            # Model-specific EMD parameters: confidence, tile overlap, and preprocessing.
            arguments=";".join([
                "score_threshold 0.15",       # Minimum model confidence.
                "nms_threshold 0.7",          # YOLO IoU threshold within each tile.
                "upsample 0",                 # Disable 2x preprocessing upsampling.
                "upsample_threshold 4",       # Upsample imagery at least 4 m per pixel.
                "tile_overlap 0.35",          # Overlap 35% between adjacent model tiles.
                "percent_clip_stretch 0",     # Disable the optional percentile stretch.
            ]),
            # Apply ArcGIS NMS to detections after the model returns them.
            run_nms="NMS",
            # Output field containing each polygon's confidence score.
            confidence_score_field="Confidence",
            # Output field containing the predicted class value.
            class_value_field="Class",
            # Maximum overlap ArcGIS permits between retained NMS detections.
            max_overlap_ratio=0.25,
            # Treat mosaics as one image rather than processing input items separately.
            processing_mode="PROCESS_AS_MOSAICKED_IMAGE",
            # Keep map-space coordinates when interpreting and returning detections.
            use_pixelspace="NO_PIXELSPACE",
            # Optional object-of-interest selection; empty processes all model classes.
            in_objects_of_interest="",
        )


if __name__ == "__main__":
    main()
