"""Raster-function helpers for tiling, preprocessing, and reconciliation."""

import math
import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from shapely.validation import make_valid


def percentile_stretch(pixels):
    """Stretch each band over valid, non-black pixels in the current block."""
    valid = np.any(pixels != 0, axis=0) & np.all(np.isfinite(pixels), axis=0)
    stretched = np.zeros(pixels.shape, dtype=np.uint8)
    if not valid.any():
        print("Percent clip stretch: no valid, non-black pixels in this block")
        return stretched
    for band in range(pixels.shape[0]):
        values = pixels[band].astype(np.float32)
        low, high = np.percentile(values[valid], (0.5, 99.5))
        if high <= low:
            print(f"Percent clip stretch: band {band + 1} has no contrast")
            stretched[band, valid] = np.clip(values[valid], 0, 255).astype(np.uint8)
            continue
        stretched[band, valid] = np.clip(
            (values[valid] - low) * (255.0 / (high - low)), 0, 255
        ).astype(np.uint8)
    return stretched


def tile_origins(size, tile_size, overlap):
    """Cover an axis with tiles, anchoring the final tile at the far edge."""
    if size <= tile_size:
        return [0]
    step = max(1, int(tile_size * (1.0 - overlap)))
    origins = list(range(0, size - tile_size + 1, step))
    if origins[-1] != size - tile_size:
        origins.append(size - tile_size)
    return origins


def reconcile_detections(candidates, width, height, padding):
    """Remove only clear cross-tile duplicates and covered edge fragments."""
    core = box(padding, padding, width - padding, height - padding)
    prepared = []
    for polygon, score, class_id, tile_id, clipped in candidates:
        coords = np.asarray(polygon, dtype=np.float32)
        if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) < 3 or not np.isfinite(coords).all():
            raise ValueError("Detector returned an invalid polygon")
        geometry = Polygon(coords)
        if not geometry.is_valid:
            geometry = make_valid(geometry)
            if geometry.geom_type == 'GeometryCollection':
                parts = [part for part in geometry.geoms if part.geom_type in ('Polygon', 'MultiPolygon')]
                if not parts:
                    print("Discarding a detection without polygonal area")
                    continue
                geometry = unary_union(parts)
        if geometry.is_empty or geometry.area <= 0:
            print("Discarding a degenerate detection polygon")
            continue
        if geometry.intersection(core).area <= 0:
            continue
        prepared.append((coords, float(score), class_id, tile_id, clipped, geometry))

    kept = []
    grid = {}
    grid_size = 512
    for candidate in sorted(prepared, key=lambda item: (item[4], -item[1])):
        coords, score, class_id, tile_id, clipped, geometry = candidate
        min_x, min_y, max_x, max_y = geometry.bounds
        cells = [
            (x, y)
            for x in range(math.floor(min_x / grid_size), math.floor(max_x / grid_size) + 1)
            for y in range(math.floor(min_y / grid_size), math.floor(max_y / grid_size) + 1)
        ]
        nearby = set()
        for cell in cells:
            nearby.update(grid.get(cell, ()))

        duplicate = False
        for index in nearby:
            other = kept[index]
            if tile_id == other[3] or class_id != other[2]:
                continue
            intersection = geometry.intersection(other[5]).area
            if intersection <= 0:
                continue
            union = geometry.area + other[5].area - intersection
            if intersection / union >= 0.85 or (
                clipped and not other[4] and intersection / geometry.area >= 0.8
            ):
                duplicate = True
                break
        if not duplicate:
            index = len(kept)
            kept.append(candidate)
            for cell in cells:
                grid.setdefault(cell, []).append(index)

    return (
        [item[5] for item in kept],
        np.array([item[1] for item in kept], dtype=np.float32),
        np.array([item[2] for item in kept], dtype=np.uint8),
    )


def calculate_rectangle_size_from_batch_size(batch_size):
    """
    Calculate the number of tiles vertically and horizontally given a batch size
    :param batch_size: the batch size
    :return: number of tiles vertically and horizontally, batch_height and batch_width
    """
    batch_height = int(math.sqrt(batch_size) + 0.5)
    batch_width = int(batch_size / batch_height)

    if batch_height * batch_width > batch_size:
        if batch_height >= batch_width:
            batch_height = batch_height - 1
        else:
            batch_width = batch_width - 1

    if (batch_height + 1) * batch_width <= batch_size:
        batch_height = batch_height + 1
    if (batch_width + 1) * batch_height <= batch_size:
        batch_width = batch_width + 1

    # swap col and row to make a horizontal rect
    if batch_height > batch_width:
        batch_height, batch_width = batch_width, batch_height

    if batch_height * batch_width != batch_size:
        return batch_size, 1

    return batch_height, batch_width


def get_tile_size(model_height, model_width, padding, batch_height, batch_width):
    """
    Calculate the super tile dimension given model height, padding, the number of tiles vertically and horizontally
    :param model_height: the model's height
    :param model_width: the model's width
    :param padding: padding
    :param batch_height: the number of tiles vertically
    :param batch_width: the number of tiles horizontally
    :return: super tile height and width, tile_height and tile_width
    """
    tile_height = (model_height - 2 * padding) * batch_height
    tile_width = (model_width - 2 * padding) * batch_width

    return tile_height, tile_width


def tile_to_batch(pixel_block, model_height, model_width, padding, fixed_tile_size=True, **kwargs):
    """
    Convert a super tile to a batch of mini tiles
    :param pixel_block: the super tile numpy array
    :param model_height: the model's height
    :param model_width: the model's width
    :param padding: padding, the padding in each mini tile
    :param fixed_tile_size: if True, the pixel block is filled to have batch_height x batch_width
    :param kwargs: needed to give batch_height and batch_width if fixed_tile_size is True
    :return: batch, batch_height, batch_width
    """
    inner_width = model_width - 2 * padding
    inner_height = model_height - 2 * padding

    band_count, pb_height, pb_width = pixel_block.shape
    pixel_type = pixel_block.dtype

    if fixed_tile_size is True:
        batch_height = kwargs['batch_height']
        batch_width = kwargs['batch_width']
    else:
        batch_height = math.ceil((pb_height - 2 * padding) / inner_height)
        batch_width = math.ceil((pb_width - 2 * padding) / inner_width)

    batch = np.zeros(shape=(batch_width * batch_height, band_count, model_height, model_width), dtype=pixel_type)
    for b in range(batch_width * batch_height):
        y = int(b / batch_width)
        x = int(b % batch_width)

        sub_pixel_block = pixel_block[:, y * inner_height: y * inner_height + model_height,
                    x * inner_width: x * inner_width + model_width]
        sub_pixel_block_shape = sub_pixel_block.shape
        batch[b, :, :sub_pixel_block_shape[1], :sub_pixel_block_shape[2]] = sub_pixel_block

    return batch, batch_height, batch_width


def batch_to_tile(batch, batch_height, batch_width):
    """
    Convert a batch of mini tiles to a super flat tile
    :param batch: batch numpy array [B, D, H, W]
    :param batch_height: number of tiles vertically
    :param batch_width: number of tiles horizontally
    :return: tile numpy array [D, H, W]
    """
    batch_size, bands, inner_height, inner_width = batch.shape
    tile = np.zeros(shape=(bands, inner_height * batch_height, inner_width * batch_width), dtype=batch.dtype)

    for b in range(batch_width * batch_height):
        y = int(b / batch_width)
        x = int(b % batch_width)

        tile[:, y * inner_height: (y+1) * inner_height, x * inner_width:(x+1) * inner_width] = batch[b]

    return tile


def remove_polygons_in_padding(polygons, image_height, image_width, padding):
    """
    Remove polygons that fall entirely within padding regions
    :param polygons: list of polygon coordinate arrays
    :param image_height: model height
    :param image_width: model width
    :param padding: padding size
    :return: filtered list of polygons
    """
    keep_indices = []
    for i, polygon in enumerate(polygons):
        # Check if polygon has any points outside padding region
        has_valid_point = False
        for point in polygon:
            y, x = point[0], point[1]
            if (padding < y < image_height - padding) and (padding < x < image_width - padding):
                has_valid_point = True
                break
        if has_valid_point:
            keep_indices.append(i)
    
    return [polygons[i] for i in keep_indices]


def batch_detection_results_to_tile_results(
        batch_polygons,
        batch_scores,
        batch_classes,
        image_height,
        image_width,
        padding,
        batch_width):
    """
    Convert batch of detection results to tile-level results
    :param batch_polygons: list of polygon lists
    :param batch_scores: list of score arrays
    :param batch_classes: list of class arrays
    :param image_height: model height
    :param image_width: model width
    :param padding: padding in mini tile
    :param batch_width: number of mini tiles horizontally
    :return: combined polygons, scores, classes
    """
    inner_width = image_width - 2 * padding
    inner_height = image_height - 2 * padding

    # Remove polygons in padding and adjust coordinates
    for batch_idx in range(len(batch_polygons)):
        y, x = int(batch_idx // batch_width), int(batch_idx % batch_width)
        
        # Keep scores and classes aligned with the polygons retained from this tile.
        keep = [
            i for i, polygon in enumerate(batch_polygons[batch_idx])
            if any(
                padding < point[0] < image_width - padding
                and padding < point[1] < image_height - padding
                for point in polygon
            )
        ]
        batch_polygons[batch_idx] = [batch_polygons[batch_idx][i] for i in keep]
        batch_scores[batch_idx] = batch_scores[batch_idx][keep]
        batch_classes[batch_idx] = batch_classes[batch_idx][keep]
        
        # Adjust coordinates from mini-tile space to super-tile space
        for poly_idx in range(len(batch_polygons[batch_idx])):
            for point_idx in range(len(batch_polygons[batch_idx][poly_idx])):
                # Apply offset for tile position in batch
                batch_polygons[batch_idx][poly_idx][point_idx][0] = \
                    batch_polygons[batch_idx][poly_idx][point_idx][0] - padding + x * inner_width
                batch_polygons[batch_idx][poly_idx][point_idx][1] = \
                    batch_polygons[batch_idx][poly_idx][point_idx][1] - padding + y * inner_height

    # Combine all batches
    polygons = []
    scores = np.empty(shape=(0))
    classes = np.empty(shape=(0), dtype=np.uint8)
    
    for batch_idx in range(len(batch_polygons)):
        polygons.extend(batch_polygons[batch_idx])
        scores = np.concatenate((scores, batch_scores[batch_idx]))
        classes = np.concatenate((classes, batch_classes[batch_idx])).astype(np.uint8)

    return polygons, scores, classes


def get_available_device(max_memory=0.8):
    """
    Select available device based on memory utilization
    :param max_memory: maximum memory utilization ratio considered available
    :return: GPU id or -1/0 if no GPU available
    """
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
