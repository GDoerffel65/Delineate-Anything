"""ArcGIS Python Raster Function for Delineate Anything v2."""

import json
import os
import importlib.util
import numpy as np
from shapely.geometry.polygon import orient

try:
    import arcpy
    HAS_ARCPY = True
except ImportError:
    HAS_ARCPY = False


def _load_local_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(__file__), filename))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load local module {filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def get_available_device(max_memory=0.8):
    """Select available GPU based on memory utilization"""
    try:
        import GPUtil
    except ModuleNotFoundError:
        return 0

    GPUs = GPUtil.getGPUs()
    freeMemory = 0
    available = -1
    for GPU in GPUs:
        if GPU.memoryUtil > max_memory:
            continue
        if GPU.memoryFree >= freeMemory:
            freeMemory = GPU.memoryFree
            available = GPU.id

    return available


class GeometryType:
    """Geometry type constants"""
    Point = 1
    Multipoint = 2
    Polyline = 3
    Polygon = 4


class delineate_anything_raster_function:
    """
    Wrapper for Delineate Anything v2 deep learning model

    Follows the standard Esri Python Raster Function (PRF) pattern:
    - Wrapper class handles parameter management and ArcGIS integration
    - Child detector (ChildObjectDetector) handles actual inference
    - Batch processing via raster_function_utils
    """

    def __init__(self):
        self.name = 'Delineate Anything v2'
        self.description = 'Global Foundation Model for Agricultural Field Boundary Detection'
        self.child_object_detector = None

    def initialize(self, **kwargs):
        """Initialize wrapper and load child detector"""
        if 'model' not in kwargs:
            return

        model = kwargs['model']
        model_as_file = True

        try:
            with open(model, 'r') as f:
                self.json_info = json.load(f)
        except FileNotFoundError:
            try:
                self.json_info = json.loads(model)
                model_as_file = False
            except json.decoder.JSONDecodeError:
                raise Exception("Invalid model argument")

        device = None
        if 'device' in kwargs:
            device = kwargs['device']
            if device == -2:
                device = get_available_device()

        if device is not None:
            if device >= 0:
                try:
                    import torch
                    torch.cuda.set_device(device)
                    if HAS_ARCPY:
                        arcpy.env.processorType = "GPU"
                        arcpy.env.gpuId = str(device)
                except Exception:
                    raise Exception("PyTorch is not installed or GPU not available")
            else:
                if HAS_ARCPY:
                    arcpy.env.processorType = "CPU"

        # Load child detector
        try:
            # Import child detector module
            ChildObjectDetector = _load_local_module(
                '_delineate_anything_inference', 'delineate_anything_inference.py'
            ).ChildObjectDetector

            self.child_object_detector = ChildObjectDetector()
            self.child_object_detector.initialize(model, model_as_file)

            if HAS_ARCPY:
                arcpy.AddMessage(f"✓ {self.name} initialized successfully")

        except Exception as e:
            if HAS_ARCPY:
                arcpy.AddError(f"Failed to initialize child detector: {e}")
            raise

    def getParameterInfo(self):
        """Return parameter definitions"""
        required_parameters = [
            {
                'name': 'raster',
                'dataType': 'raster',
                'required': True,
                'displayName': 'Raster',
                'description': 'Input Raster'
            },
            {
                'name': 'model',
                'dataType': 'string',
                'required': True,
                'displayName': 'Input Model Definition (EMD) File',
                'description': 'Input model definition (EMD) JSON file'
            },
            {
                'name': 'device',
                'dataType': 'numeric',
                'required': False,
                'displayName': 'Device ID',
                'description': 'Device ID (-2 for auto, -1 for CPU, >=0 for GPU ID)'
            }
        ]

        if self.child_object_detector:
            return self.child_object_detector.getParameterInfo(required_parameters)
        return required_parameters

    def getConfiguration(self, **scalars):
        """Get configuration from child detector"""
        if self.child_object_detector:
            return self.child_object_detector.getConfiguration(**scalars)
        return {}

    def updateRasterInfo(self, **kwargs):
        if self.child_object_detector:
            self.child_object_detector.updateRasterInfo(**kwargs)
        return kwargs

    def getFields(self):
        """Return field schema"""
        template_path = os.path.join(os.path.dirname(__file__), 'feature_template.json')
        with open(template_path, 'r') as template_file:
            return json.dumps({'fields': json.load(template_file)['fields']})

    def getGeometryType(self):
        """Return geometry type as polygon"""
        return GeometryType.Polygon

    def vectorize(self, **pixelBlocks):
        """
        Main inference entry point - delegates to child detector

        Args:
            **pixelBlocks: Raster tile data and parameters

        Returns:
            Dict with output_vectors (GeoJSON)
        """
        if self.child_object_detector is not None:
            self.child_object_detector.validate_resolution()

        try:
            # Import features template
            template_path = os.path.join(os.path.dirname(__file__), 'feature_template.json')
            with open(template_path, 'r') as template_file:
                features = json.load(template_file)

            if self.child_object_detector is None:
                return {'output_vectors': json.dumps({'features': []})}

            # Run child detector's vectorize
            polygons, scores, classes = self.child_object_detector.vectorize(**pixelBlocks)

            # Convert polygon parts and holes to Esri JSON rings.
            features_list = []
            for idx, polygon in enumerate(polygons):
                try:
                    parts = [polygon] if polygon.geom_type == 'Polygon' else list(polygon.geoms)
                    rings = []
                    for part in parts:
                        if part.geom_type != 'Polygon':
                            raise ValueError(f"Unexpected geometry type: {part.geom_type}")
                        part = orient(part, sign=-1)
                        rings.append([list(point) for point in part.exterior.coords])
                        rings.extend([[list(point) for point in ring.coords] for ring in part.interiors])
                    feature = {
                        'attributes': {
                            'OID': idx + 1,
                            'Class': 'field_boundary',
                            'Confidence': float(scores[idx])
                        },
                        'geometry': {
                            'rings': rings
                        }
                    }
                    features_list.append(feature)
                except Exception as e:
                    if HAS_ARCPY:
                        arcpy.AddWarning(f"Could not create feature {idx}: {e}")
                    raise

            # Build output
            output = features
            output['features'] = features_list

            return {'output_vectors': json.dumps(output)}

        except Exception as e:
            if HAS_ARCPY:
                arcpy.AddError(f"Error in vectorize: {e}")
            import traceback
            traceback.print_exc()
            raise
