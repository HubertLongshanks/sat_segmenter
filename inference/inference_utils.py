import cv2
from typing import Optional, Union
import geopandas as gpd
import numpy as np
from rasterio.features import shapes
from rasterio.transform import Affine
from shapely.geometry import shape
from scipy.ndimage import binary_fill_holes
from warnings import warn


def fill_holes_multi_edge(
    mask: np.ndarray, kernel_size: tuple[int, int] = (3, 3)
) -> np.ndarray:
    """Fills internal holes in a 0-1 binary mask while preserving original dtype."""
    orig_dtype = mask.dtype

    binary_uint8 = (mask > 0).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
    closed = cv2.morphologyEx(binary_uint8, cv2.MORPH_CLOSE, kernel, iterations=1)

    filled = binary_fill_holes(closed)

    return filled.astype(orig_dtype)


def vectorize_mask(
    mask: np.ndarray,
    transform: Affine,
    crs: Optional[Union[str, int, object]] = None,
    output_vector_path: Optional[str] = None,
    mask_value: int = 1,
    simplify_tolerance: Optional[float] = None,
    min_poly_size: int | float | None = None,
    max_poly_size: int | float | None = None,
) -> gpd.GeoDataFrame:
    """Vectorizes a binary/classified NumPy raster mask into polygons with optional smoothing.

    Args:
        mask (np.ndarray): 2D NumPy array containing the mask values.
        transform (Affine): Rasterio Affine transform for georeferencing
          pixels.
        crs (str | int | CRS, optional): Coordinate reference system (e.g. EPSG
          code, WKT, or pyproj.CRS).
        output_vector_path (str, optional): File path to save vector output
          (.gpkg, .geojson, .shp).
        mask_value (int): Pixel value representing foreground/mask. Defaults to
          1.
        simplify_tolerance (float, optional): Distance tolerance in CRS units
          for Douglas-Peucker simplification.
        min_poly_size (float , int , optional): The minimum polygon size in CRS units to keep before simplification, will drop below this

    Returns:
        gpd.GeoDataFrame: GeoDataFrame containing the smoothed vector polygons. or None if no object are found meeting criteria
    """
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2D array, but got shape {mask.shape}")

    # Create boolean mask array indicating pixels to extract
    valid_pixels = mask == mask_value

    # Extract geometries from numpy array using rasterio.features.shapes
    results = (
        {"geometry": shape(geom), "value": val}
        for geom, val in shapes(mask, mask=valid_pixels, transform=transform)
    )

    try:
        gdf = gpd.GeoDataFrame(results)
        
        gdf = gdf.set_geometry("geometry")
        gdf = gdf.set_crs(crs)
    except:
        warn(
            "Building vector geometries for failed, this is usually because there were no detections."
        )
        return None

    if gdf.empty:
        return gdf

    gdf = gdf.explode()

    if min_poly_size is not None:
        keep_mask = gdf.area >= min_poly_size

        gdf = gdf[keep_mask]

    if max_poly_size is not None:
        keep_mask = gdf.area <= max_poly_size

        gdf = gdf[keep_mask]

    # return None if we dropped all the geoms
    if len(gdf) == 0:
        return None

    # 2. Simplify staircase edges (reduces unnecessary pixel vertices)
    if simplify_tolerance and simplify_tolerance > 0:

        gdf.geometry = gdf.geometry.buffer(simplify_tolerance).buffer(
            -1 * simplify_tolerance
        )

        gdf["geometry"] = gdf["geometry"].simplify(
            simplify_tolerance, preserve_topology=True
        )

    # Optional: Save to file
    if output_vector_path:
        gdf.to_file(output_vector_path)

    return gdf
