import os
import random
import shutil
from pathlib import Path
import rasterio
from rasterio.features import rasterize
import geopandas as gpd
from shapely.geometry import box
import numpy as np
from osgeo import gdal


def filter_intersecting_tiffs(tiff_dir, fgb_path, output_dir):
    """
    Reads GeoTIFFs, checks for intersection with a FlatGeobuf file,
    and moves intersecting files to a new directory.
    """
    # Create the output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    print(f"Loading polygons from: {fgb_path}")
    # engine="pyogrio" is highly recommended for fast FlatGeobuf reading
    polygons_gdf = gpd.read_file(fgb_path, engine="pyogrio")

    # Grab all .tif and .tiff files in the directory
    tiff_paths = list(Path(tiff_dir).glob("*.tif")) + list(
        Path(tiff_dir).glob("*.tiff")
    )
    print(f"Found {len(tiff_paths)} GeoTIFFs to evaluate.\n")

    moved_count = 0

    for tif_path in tiff_paths:
        try:
            # Open TIFF to read its spatial metadata (does not load pixel data)
            with rasterio.open(tif_path) as src:
                bounds = src.bounds
                tiff_crs = src.crs

            if not tiff_crs:
                print(f"Warning: {tif_path.name} has no CRS defined. Skipping.")
                continue

            # Create a Shapely polygon from the TIFF bounding box
            tiff_bbox = box(bounds.left, bounds.bottom, bounds.right, bounds.top)

            # Create a temporary GeoDataFrame for the bounding box to handle CRS transformations safely
            bbox_gdf = gpd.GeoDataFrame({"geometry": [tiff_bbox]}, crs=tiff_crs)

            # Reproject the bounding box to match the FGB file's CRS if they differ
            # (It is much faster to reproject the single bbox than the entire FGB layer)
            if bbox_gdf.crs != polygons_gdf.crs:
                bbox_gdf = bbox_gdf.to_crs(polygons_gdf.crs)

            # Check if the TIFF bounding box intersects any polygon in the FGB file
            # .any() returns True if it intersects at least one feature
            intersects = polygons_gdf.intersects(bbox_gdf.geometry.iloc[0]).any()

            if intersects:
                dest_path = Path(output_dir) / tif_path.name
                shutil.move(str(tif_path), str(dest_path))
                moved_count += 1
                print(f"Moved: {tif_path.name}")

        except Exception as e:
            print(f"Error processing {tif_path.name}: {e}")

    print(f"\nProcess complete. Moved {moved_count} out of {len(tiff_paths)} files.")


def rasterize_fgb_to_chips(
    chips_dir: str,
    fgb_path: str,
    output_dir: str,
    target_shape: tuple[int, int],  # Expected format: (height, width)
    file_ext: str = "*.tif",
):
    """
    Iterates over raster chips in a directory, extracts matching polygons
    from a FlatGeobuf file, rasterizes them, and zero-pads to target_shape if necessary.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    chip_paths = list(Path(chips_dir).glob(file_ext))
    target_h, target_w = target_shape

    for chip_path in chip_paths:
        with rasterio.open(chip_path) as src:
            # 1. Spatial Filter: Read ONLY polygons within this chip's extent
            gdf = gpd.read_file(fgb_path, bbox=tuple(src.bounds))

            # 2. CRS Alignment: Project vectors to match the raster if needed
            if not gdf.empty and gdf.crs != src.crs:
                gdf = gdf.to_crs(src.crs)

            # 3. Rasterize: Convert vectors to pixel arrays matching source size
            if gdf.empty:
                mask = np.zeros((src.height, src.width), dtype=np.uint8)
            else:
                shapes = ((geom, 1) for geom in gdf.geometry if geom is not None)
                mask = rasterize(
                    shapes=shapes,
                    out_shape=(src.height, src.width),
                    transform=src.transform,
                    fill=0,
                    dtype=rasterio.uint8,
                )

            # 4. Zero-Padding: Pad bottom and right edges if smaller than target_shape
            pad_h = max(0, target_h - mask.shape[0])
            pad_w = max(0, target_w - mask.shape[1])

            if pad_h > 0 or pad_w > 0:
                mask = np.pad(
                    mask, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0
                )

            # 5. Metadata Update: Sync height/width metadata with the padded array dimensions
            out_meta = src.meta.copy()
            out_meta.update(
                {
                    "count": 1,
                    "dtype": "uint8",
                    "nodata": 0,
                    "height": mask.shape[0],
                    "width": mask.shape[1],
                }
            )

            # 6. Save: Write the generated mask to disk
            out_file = Path(output_dir) / f"{chip_path.stem}_mask.tif"
            with rasterio.open(out_file, "w", **out_meta) as dest:
                dest.write(mask, 1)


def batch_chip_rasters_gdal(
    input_dir: str,
    output_dir: str,
    chip_size: int = 512,
    stride: int = 256,
    file_ext: str = "*.tif",
):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    input_paths = list(Path(input_dir).glob(file_ext))

    for img_path in input_paths:
        ds = gdal.Open(str(img_path))
        if ds is None:
            continue

        width, height = ds.RasterXSize, ds.RasterYSize
        stem = img_path.stem

        for y in range(0, height, stride):
            for x in range(0, width, stride):
                out_path = str(Path(output_dir) / f"{stem}_{x}_{y}.tif")
                gdal.Translate(out_path, ds, srcWin=[x, y, chip_size, chip_size])


def remove_high_nodata_tifs(
    directory: str,
    threshold: float = 0.50,
    default_nodata: float = 0,
    file_ext: str = "*.tif",
):
    tif_paths = list(Path(directory).glob(file_ext))
    removed_count = 0

    for path in tif_paths:
        with rasterio.open(path) as src:
            # Read first band
            data = src.read(1)
            nodata_val = src.nodata if src.nodata is not None else default_nodata

            # Calculate nodata pixel ratio
            if np.isnan(nodata_val):
                nodata_pixels = np.isnan(data).sum()
            else:
                nodata_pixels = (data == nodata_val).sum()

            nodata_ratio = nodata_pixels / data.size

        # Delete after file context closes
        if nodata_ratio > threshold:
            path.unlink()
            removed_count += 1
            print(f"Deleted {path.name} ({nodata_ratio:.1%} NoData)")

    print(f"Done. Removed {removed_count} of {len(tif_paths)} files.")



import os
import random
import shutil
from pathlib import Path
import rasterio


def _get_bounds(file_path):
    """Helper to extract spatial bounds using rasterio."""
    with rasterio.open(file_path) as src:
        return src.bounds


def _bounds_intersect(box1, box2):
    """Check if two raster bounding boxes intersect or touch spatially."""
    # Strict inequality (< and >) detects tiles that share an edge or corner
    return not (
        box1.right < box2.left
        or box1.left > box2.right
        or box1.top < box2.bottom
        or box1.bottom > box2.top
    )


def split_val_and_purge_neighbors(
    src_chips: str,
    src_masks: str,
    dst_chips: str,
    dst_masks: str,
    number_chips: int = 150,
):
    # Ensure destination directories exist
    os.makedirs(dst_chips, exist_ok=True)
    os.makedirs(dst_masks, exist_ok=True)

    # Filter for valid raster files
    src_chips_names = [
        os.path.join(src_chips, f)
        for f in os.listdir(src_chips)
        if f.lower().endswith((".tif", ".tiff"))
    ]

    if not src_chips_names:
        print("No chips found in source directory.")
        return

    print("Precomputing spatial bounds for all chips...")
    chip_bounds = {}
    for name in src_chips_names:
        try:
            chip_bounds[name] = _get_bounds(name)
        except Exception as e:
            print(f"Warning: Could not read bounds for {name}: {e}")

    available_chips = list(chip_bounds.keys())
    random.shuffle(available_chips)

    # 1. Select the seed chips for validation
    val_seeds = set(available_chips[:number_chips])

    # 2. Identify remaining source chips that touch/intersect any validation seed
    neighbors_to_delete = set()
    for seed in val_seeds:
        seed_box = chip_bounds[seed]
        for other in available_chips:
            # Only target non-validation chips
            if other not in val_seeds:
                if _bounds_intersect(seed_box, chip_bounds[other]):
                    neighbors_to_delete.add(other)

    # 3. MOVE selected validation seeds and their masks to dst
    chips_moved = 0
    masks_moved = 0
    for chip_path in val_seeds:
        mask_filename = f"{Path(chip_path).stem}_mask.tif"
        src_mask_path = os.path.join(src_masks, mask_filename)

        dst_chip_path = os.path.join(dst_chips, os.path.basename(chip_path))
        dst_mask_path = os.path.join(dst_masks, mask_filename)

        if os.path.exists(chip_path):
            shutil.move(chip_path, dst_chip_path)
            chips_moved += 1

        if os.path.exists(src_mask_path):
            shutil.move(src_mask_path, dst_mask_path)
            masks_moved += 1

    # 4. DELETE neighbor chips and masks from src to eliminate leakage
    chips_deleted = 0
    masks_deleted = 0
    for chip_path in neighbors_to_delete:
        mask_filename = f"{Path(chip_path).stem}_mask.tif"
        src_mask_path = os.path.join(src_masks, mask_filename)

        if os.path.exists(chip_path):
            try:
                os.remove(chip_path)
                chips_deleted += 1
            except OSError as e:
                print(f"Error deleting chip {chip_path}: {e}")

        if os.path.exists(src_mask_path):
            try:
                os.remove(src_mask_path)
                masks_deleted += 1
            except OSError as e:
                print(f"Error deleting mask {src_mask_path}: {e}")

    print("\n--- Split & Purge Complete ---")
    print(f"Validation chips moved to '{dst_chips}': {chips_moved} (masks: {masks_moved})")
    print(f"Buffer neighbors deleted from '{src_chips}': {chips_deleted} (masks: {masks_deleted})")