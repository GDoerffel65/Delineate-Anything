"""YOLO inference implementation for Delineate Anything v2."""

import json
import os
import importlib.util
import shutil
import tempfile
import urllib.request
import warnings
import traceback
import numpy as np
import cv2
from shapely.affinity import affine_transform

_spec = importlib.util.spec_from_file_location(
    '_delineate_anything_raster_function_utils',
    os.path.join(os.path.dirname(__file__), 'raster_function_utils.py')
)
if _spec is None or _spec.loader is None:
    raise ImportError("Cannot load local raster_function_utils.py")
raster_function_utils = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(raster_function_utils)


def _download_model(model_file, model_url):
    """Download a model checkpoint to its final path without leaving partial files."""
    model_dir = os.path.dirname(model_file)
    os.makedirs(model_dir, exist_ok=True)
    file_descriptor, temporary_file = tempfile.mkstemp(
        prefix=f'.{os.path.basename(model_file)}.',
        suffix='.download',
        dir=model_dir,
    )
    os.close(file_descriptor)

    try:
        request = urllib.request.Request(
            model_url,
            headers={'User-Agent': 'DelineateAnything-ArcGIS'},
        )
        with urllib.request.urlopen(request, timeout=600) as response:
            with open(temporary_file, 'wb') as output:
                shutil.copyfileobj(response, output)

        if os.path.getsize(temporary_file) == 0:
            raise RuntimeError("The downloaded model file is empty")

        os.replace(temporary_file, model_file)
        print(f"✓ Model downloaded: {model_file}")
    except Exception as error:
        raise RuntimeError(
            f"Could not download the model from {model_url}: {error}"
        ) from error
    finally:
        if os.path.exists(temporary_file):
            os.remove(temporary_file)


def _boolean_parameter(value, name):
    if isinstance(value, str):
        if value.lower() not in ('true', 'false', '1', '0'):
            raise ValueError(f"{name} must be True or False, got {value!r}")
        return value.lower() in ('true', '1')
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return bool(value)
    raise ValueError(f"{name} must be True or False, got {value!r}")


warnings.filterwarnings('ignore')

# Check dependencies
DEPENDENCY_ERRORS = []

try:
    import torch
    torch.set_num_threads(1)
except ImportError as e:
    DEPENDENCY_ERRORS.append(f"torch: {e}")
    torch = None

try:
    from ultralytics import YOLO
except ImportError as e:
    DEPENDENCY_ERRORS.append(f"ultralytics: {e}")
    YOLO = None


class ChildObjectDetector:
    """Child detector for YOLO segmentation model"""

    def __init__(self):
        self.name = 'Delineate Anything v2 Child Detector'
        self.model = None
        self.json_info = None
        self.score_threshold = 0.15
        self.nms_threshold = 0.5
        self.padding = 32
        self.upsample = True
        self.upsample_threshold = 4.0
        self.ground_resolution = None
        self.tile_overlap = 0.35
        self.percent_clip_stretch = False

    def initialize(self, model, model_as_file):
        """Initialize the model"""
        try:
            if DEPENDENCY_ERRORS:
                raise Exception(f"Missing dependencies: {', '.join(DEPENDENCY_ERRORS)}")

            # Load EMD
            if model_as_file:
                with open(model, 'r') as f:
                    self.json_info = json.load(f)
                model_dir = os.path.dirname(model)
            else:
                self.json_info = json.loads(model)
                model_dir = os.getcwd()

            # Load YOLO model
            model_file = self.json_info.get('ModelFile', 'models/yolov8/DelineateAnythingv2.pt')
            if not os.path.isabs(model_file):
                model_file = os.path.join(model_dir, model_file)

            if not os.path.exists(model_file):
                model_url = self.json_info.get('ModelDownloadUrl')
                auto_download = _boolean_parameter(
                    self.json_info.get('ModelAutoDownload', False),
                    'ModelAutoDownload',
                )
                if auto_download and model_url:
                    _download_model(model_file, model_url)
                else:
                    raise FileNotFoundError(
                        f"Model file not found: {model_file}. "
                        "Download it manually or enable ModelAutoDownload in the EMD."
                    )

            self.model = YOLO(model_file)
            self.padding = self.json_info.get('Padding', 32)

            print(f"✓ Model initialized: {model_file}")

        except Exception as e:
            print(f"ERROR in initialize: {e}")
            raise

    def getParameterInfo(self, required_parameters=None):
        """Return parameter info"""
        if required_parameters is None:
            required_parameters = []

        additional = [
            {
                'name': 'score_threshold',
                'dataType': 'numeric',
                'required': False,
                'value': 0.15,
                'displayName': 'Confidence Threshold',
                'description': 'Detection confidence threshold (0.0-1.0), default 0.15'
            },
            {
                'name': 'nms_threshold',
                'dataType': 'numeric',
                'required': False,
                'value': 0.5,
                'displayName': 'YOLO NMS IoU Threshold',
                'description': 'YOLO overlap threshold for non-maximum suppression (0.0-1.0); lower values suppress more detections. Default 0.5'
            },
            {
                'name': 'upsample',
                'dataType': 'boolean',
                'required': False,
                'value': False,
                'displayName': 'Upsample',
                'description': 'Upsample coarse imagery (above threshold - see below) by 2x before inference.'
            },
            {
                'name': 'upsample_threshold',
                'dataType': 'numeric',
                'required': False,
                'value': 4.0,
                'displayName': 'Upsample Threshold (m)',
                'description': 'Upsample when the ground pixel size is at least this many metres.'
            },
            {
                'name': 'tile_overlap',
                'dataType': 'numeric',
                'required': False,
                'value': 0.35,
                'displayName': 'Tile Overlap',
                'description': 'Fraction of overlap between model tiles (0.0-0.9), default 0.35.'
            },
            {
                'name': 'percent_clip_stretch',
                'dataType': 'boolean',
                'required': False,
                'value': False,
                'displayName': '0.5%-99.5% Stretch',
                'description': 'Apply an additional per-block percentile stretch before inference. Only apply of not done on Imagery already'
            }
        ]

        return required_parameters + additional

    def getConfiguration(self, **scalars):
        """Return configuration"""
        imageHeight = self.json_info.get('ImageHeight', 512)
        imageWidth = self.json_info.get('ImageWidth', 512)

        # Update thresholds from scalars
        self.score_threshold = float(scalars.get('score_threshold', 0.15))
        self.nms_threshold = float(scalars.get('nms_threshold', 0.5))
        self.upsample = _boolean_parameter(scalars.get('upsample', True), 'upsample')
        self.upsample_threshold = float(scalars.get('upsample_threshold', 4.0))
        if not np.isfinite(self.upsample_threshold) or self.upsample_threshold <= 0:
            raise ValueError("upsample_threshold must be a positive finite number in metres")
        self.tile_overlap = float(scalars.get('tile_overlap', 0.35))
        if not np.isfinite(self.tile_overlap) or not 0 <= self.tile_overlap <= 0.9:
            raise ValueError("tile_overlap must be between 0 and 0.9")
        self.percent_clip_stretch = _boolean_parameter(
            scalars.get('percent_clip_stretch', False), 'percent_clip_stretch'
        )
        self.ground_resolution = None

        # Compute tile sizes
        tx = imageWidth + 2 * self.padding
        ty = imageHeight + 2 * self.padding

        config = {
            'imageHeight': imageHeight,
            'imageWidth': imageWidth,
            'padding': self.padding,
            'inheritProperties': 2 | 4 | 8,
            'inputMask': True,
            'dataRange': (0, 255),
            'spatialReference': {},
            'tx': tx,
            'ty': ty,
        }

        if 'ExtractBands' in self.json_info:
            config['extractBands'] = tuple(self.json_info['ExtractBands'])

        return config

    def updateRasterInfo(self, **kwargs):
        if not self.upsample:
            return

        import arcpy

        info = kwargs['raster_info']
        cell_x, cell_y = info['cellSize']
        extent = info['extent']
        sr_info = info['spatialReference']
        if isinstance(sr_info, dict):
            if sr_info.get('latestWkid') or sr_info.get('wkid'):
                sr_info = sr_info.get('latestWkid') or sr_info['wkid']
            elif sr_info.get('wkt'):
                spatial_reference = arcpy.SpatialReference()
                spatial_reference.loadFromString(sr_info['wkt'])
                sr_info = spatial_reference
            else:
                raise ValueError("Input raster has no usable spatial reference")
        if not hasattr(sr_info, 'type'):
            sr_info = arcpy.SpatialReference(sr_info)
        if sr_info.type not in ('Projected', 'Geographic'):
            raise ValueError("Input raster must have a known projected or geographic spatial reference")
        if sr_info.type == 'Projected':
            x_m = abs(cell_x) * sr_info.metersPerUnit
            y_m = abs(cell_y) * sr_info.metersPerUnit
        else:
            x = (extent[0] + extent[2]) / 2.0
            y = (extent[1] + extent[3]) / 2.0
            origin = arcpy.PointGeometry(arcpy.Point(x, y), sr_info)
            x_end = arcpy.PointGeometry(arcpy.Point(x + abs(cell_x), y), sr_info)
            y_end = arcpy.PointGeometry(arcpy.Point(x, y + abs(cell_y)), sr_info)
            x_m = origin.angleAndDistanceTo(x_end, 'GEODESIC')[1]
            y_m = origin.angleAndDistanceTo(y_end, 'GEODESIC')[1]
        self.ground_resolution = (x_m + y_m) / 2.0
        if not np.isfinite(self.ground_resolution) or self.ground_resolution <= 0:
            raise ValueError("Input raster has an invalid ground pixel size")

    def validate_resolution(self):
        if self.upsample and self.ground_resolution is None:
            raise RuntimeError("Upsampling requires input raster cell size and spatial reference metadata")

    def vectorize(self, **pixelBlocks):
        """Main inference method"""
        self.validate_resolution()
        try:
            raster_pixels = pixelBlocks.get('raster_pixels')
            raster_mask = pixelBlocks.get('raster_mask')

            if raster_pixels is None:
                raise ValueError("No input raster pixels were provided")

            # Apply mask
            if raster_mask is not None:
                raster_pixels = np.where(raster_mask == 0, 0, raster_pixels)

            if self.percent_clip_stretch:
                raster_pixels = raster_function_utils.percentile_stretch(raster_pixels)

            scale = 2 if self.upsample and self.ground_resolution >= self.upsample_threshold else 1
            if scale == 2:
                if raster_pixels.dtype != np.uint8:
                    if raster_pixels.max() > 1.0:
                        raster_pixels = np.clip(raster_pixels, 0, 255).astype(np.uint8)
                    else:
                        raster_pixels = (np.clip(raster_pixels, 0, 1) * 255).astype(np.uint8)
                image = np.transpose(raster_pixels, (1, 2, 0))
                image = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                if image.ndim == 2:
                    image = image[:, :, np.newaxis]
                raster_pixels = np.transpose(image, (2, 0, 1))

            imageHeight = self.json_info.get('ImageHeight', 512)
            imageWidth = self.json_info.get('ImageWidth', 512)

            _, block_height, block_width = raster_pixels.shape
            y_origins = raster_function_utils.tile_origins(block_height, imageHeight, self.tile_overlap)
            x_origins = raster_function_utils.tile_origins(block_width, imageWidth, self.tile_overlap)
            candidates = []
            for y in y_origins:
                for x in x_origins:
                    tile = np.zeros((raster_pixels.shape[0], imageHeight, imageWidth), dtype=raster_pixels.dtype)
                    block = raster_pixels[:, y:y + imageHeight, x:x + imageWidth]
                    tile[:, :block.shape[1], :block.shape[2]] = block
                    polygons, scores, classes = self._run_inference(tile)
                    if len(polygons) != len(scores) or len(polygons) != len(classes):
                        raise ValueError("Detector returned mismatched polygon, score and class counts")
                    for polygon, score, class_id in zip(polygons, scores, classes):
                        coords = np.asarray(polygon, dtype=np.float32)
                        if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) < 3:
                            raise ValueError("Detector returned an invalid polygon")
                        clipped = (
                            (x > 0 and np.min(coords[:, 0]) <= 1)
                            or (x + imageWidth < block_width and np.max(coords[:, 0]) >= imageWidth - 2)
                            or (y > 0 and np.min(coords[:, 1]) <= 1)
                            or (y + imageHeight < block_height and np.max(coords[:, 1]) >= imageHeight - 2)
                        )
                        candidates.append((coords + (x, y), score, class_id, (x, y), clipped))

            padding = self.padding * scale
            polygons, scores, classes = raster_function_utils.reconcile_detections(
                candidates, block_width, block_height, padding
            )
            polygons = [
                affine_transform(polygon, [1 / scale, 0, 0, 1 / scale, -padding / scale, -padding / scale])
                for polygon in polygons
            ]
            return polygons, scores, classes

        except Exception as e:
            print(f"Error in vectorize: {e}")
            traceback.print_exc()
            raise

    def _run_inference(self, pixel_block):
        """Run YOLO inference on a tile"""
        try:
            if self.model is None:
                raise RuntimeError("YOLO model has not been initialized")
            if pixel_block is None or pixel_block.size == 0:
                raise ValueError("Cannot run inference on an empty tile")

            # Transpose from (C, H, W) to (H, W, C)
            if len(pixel_block.shape) == 3 and pixel_block.shape[0] in (1, 3, 4):
                img = np.transpose(pixel_block, (1, 2, 0))
            else:
                img = pixel_block

            # Ensure uint8
            if img.dtype != np.uint8:
                if img.max() > 1.0:
                    img = np.clip(img, 0, 255).astype(np.uint8)
                else:
                    img = (np.clip(img, 0, 1) * 255).astype(np.uint8)

            # Ensure RGB
            if len(img.shape) == 3 and img.shape[2] > 3:
                img = img[:, :, :3]
            elif len(img.shape) == 2:
                img = np.stack([img, img, img], axis=2)

            # Determine device
            device = 'cpu'
            if torch is not None and torch.cuda.is_available():
                device = 0

            # Run inference
            conf = np.clip(float(self.score_threshold), 0.0, 1.0)
            iou = np.clip(float(self.nms_threshold), 0.0, 1.0)

            results = self.model.predict(
                img,
                conf=conf,
                iou=iou,
                verbose=False,
                device=device,
                half=True,
                augment=False,
                agnostic_nms=False,
                retina_masks=True
            )

            polygons, scores, class_ids = [], [], []
            if results:
                result = results[0]
                if result.masks is not None:
                    masks = result.masks.xy
                    if result.boxes is None or len(masks) != len(result.boxes):
                        raise ValueError("YOLO returned mismatched masks and confidence scores")
                    for polygon, box in zip(masks, result.boxes):
                        coords = np.asarray(polygon, dtype=np.float32)
                        if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) < 3:
                            print("Discarding an empty or degenerate YOLO mask")
                            continue
                        polygons.append(coords)
                        scores.append(float(box.conf.item()))
                        class_ids.append(0)
                elif result.boxes is not None:
                    for box in result.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        polygons.append(np.array(
                            [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                            dtype=np.float32
                        ))
                        scores.append(float(box.conf.item()))
                        class_ids.append(0)

            return polygons, np.array(scores, dtype=np.float32), np.array(class_ids, dtype=np.uint8)

        except Exception as e:
            print(f"Inference error: {e}")
            raise
