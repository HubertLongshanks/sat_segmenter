from models.satlas_model import *
from models.DinoV3SatSegModel import *
from models.ensemble import *

from torchgeo.samplers import GriddedPatchSampler
from torchgeo.datasets import RasterDataset

import torch
from torch import Tensor
from torch.utils.data import DataLoader

import rasterio
from rasterio.transform import from_origin
from rasterio.merge import merge

from typing_extensions import Literal

import os

from osgeo import gdal

import numpy as np

from .inference_utils import *

import geopandas as gpd

import pyproj

from warnings import warn

import uuid

from copy import deepcopy

import shutil

from pathlib import Path

import math

MODELS = Literal["DINOV3", "SATLAS", "ENSEMBLE"]

gdal.UseExceptions()


def collate(batch):
    images = torch.stack([ex["image"] for ex in batch], dim=0)
    return {"images": images, "bounds": [ex["bounds"] for ex in batch]}


class SatSegmenterModel(torch.nn.Module):
    def __init__(
        self,
        model_type: MODELS,
        model_weights: str,
        skip_compile: bool = True,
        *args,
        **kwargs,
    ):
        """A class encapsulating inference capabilities for pretrained segmentation models. Assumes 512x512 img chip size.

        Args:
            model_type (MODELS): The type of pretrained weights you want to use
            model_weights (str): Path to weights file, must have 'model' atr with state dict
        """

        super().__init__(*args, **kwargs)

        assert os.path.exists(
            path=model_weights
        ), f"File: {model_weights} does not exist"

        state = torch.load(f=model_weights)

        self.model = (
            DinoV3SatSegModel()
            if model_type == "DINOV3"
            else (
                EnsembleSatSegmenterModel()
                if model_type == "ENSEMBLE"
                else SatlasPretrainSegmenter()
            )
        )
        self.model_type: MODELS = model_type

        if model_type == "SATLAS":
            self.model.replace_head()

        self.model.load_state_dict(state["model"])

        if not skip_compile:
            self.model.compile()

    def postprocess_mask(self, mask: np.ndarray) -> np.ndarray:

        return fill_holes_multi_edge(mask=mask, kernel_size=(3, 3))

    def perform_inference(
        self,
        raster_path: str,
        crs: int = 5070,
        output_path: str | None = None,
        min_poly_size: float | int | None = 15,
        max_poly_size: float | int | None = None,
        inference_res: float = 0.2,
        error_on_low_res: bool = True,
        inference_stride: int = 300,
        num_workers: int = max(1, os.cpu_count() - 2),
        confidence_thresh: float = 0.6,
        device: str = "cuda",
        batch_size: int = 64,
    ) -> gpd.GeoDataFrame | None:
        """Run patch-based model inference on a geospatial raster and return vectorized geometries.

        Tiles an input raster into sliding-window patches, executes model inference, merges
        and averages overlapping confidence masks, and vectorizes the output into polygon
        geometries filtered by size constraints. Automatically resamples the raster if its
        native resolution does not match `inference_res`.

        Args:
            raster_path (str): Path to the input raster dataset.
            crs (int, optional): EPSG code for the coordinate reference system. Must use
                distance units in meters or feet. Defaults to 5070 (NAD83 / Conus Albers).
            output_path (str | None, optional): File path to save the output vector
                dataset (e.g., GeoPackage, GeoJSON, Shapefile). If None, vector data is
                not saved to disk. Defaults to None.
            min_poly_size (float | int | None, optional): Minimum area threshold to keep
                vectorized polygons. Defaults to 15.
            max_poly_size (float | int | None, optional): Maximum area threshold to keep
                vectorized polygons. Defaults to None.
            inference_res (float, optional): Expected spatial pixel resolution for inference
                in CRS units. If the raster resolution differs, it will be resampled via
                cubic spline interpolation. Defaults to 0.2.
            error_on_low_res (bool, optional): If True, raises a RuntimeError when the native
                resolution of the input raster is lower (worse) than the requested `inference_res`.
                If False, issues a warning instead. Defaults to True.
            inference_stride (int, optional): Stride/step size in pixels for the sliding-window
                patch sampler. Defaults to 300.
            num_workers (int, optional): Number of parallel data loader worker processes.
                Defaults to `max(1, os.cpu_count() - 2)`.
            confidence_thresh (float, optional): Prediction probability threshold between 0.0
                and 1.0 used during patch merging to binarize output masks. Defaults to 0.7.
            device (str, optional): Computation device for PyTorch execution (e.g., 'cuda', 'cpu').
                Defaults to "cuda".
            batch_size (int, optional): Number of image patches per inference batch. Defaults to 64.

        Returns:
            gpd.GeoDataFrame: A GeoPandas GeoDataFrame containing the vectorized polygon
            predictions in the specified `crs`.
            None: if there are no predictions positve

        Raises:
            AssertionError: If `raster_path` does not exist, is not a file, or if the CRS
                units are not in meters/feet.
            RuntimeError: If the raster's native CRS does not match the provided `crs` parameter,
                or if `error_on_low_res` is True and the raster's native resolution is worse
                than `inference_res`.
        """
        inference_path = deepcopy(raster_path)
        tmpdir_resample = str(uuid.uuid4())

        assert os.path.exists(inference_path) and os.path.isfile(
            inference_path
        ), f"File: {inference_path} does not exist"

        assert pyproj.CRS.from_epsg(crs).axis_info[0].unit_name in (
            "metres",
            "feet",
            "metre",
            "foot",
        ), f"CRS not in metres or feet: {pyproj.CRS.from_epsg(crs).axis_info[0].unit_name}, recommend running in a CRS that is."

        with rasterio.open(fp=inference_path) as f:
            if not pyproj.CRS.from_epsg(f.crs.to_epsg()).is_exact_same(
                pyproj.CRS.from_epsg(code=crs)
            ):
                raise RuntimeError("Passed CRS and CRS of raster file do not match.")

            # possible resampling that occurs in a temp file if needed

            if (
                not math.isclose(abs(f.transform.a), inference_res, rel_tol=1e-5)
                or not math.isclose(abs(f.transform.e), inference_res, rel_tol=1e-5)
            ) and (
                abs(f.transform.a) > inference_res or abs(f.transform.e) > inference_res
            ):
                if error_on_low_res:
                    raise RuntimeError(
                        f"Raster resolution of {f.transform.a}:{f.transform.e} is greater than inference resolution of {inference_res}, this can cause a large drop in performance of the model"
                    )
                else:
                    warn(
                        f"Raster resolution of {f.transform.a}:{f.transform.e} is greater than inference resolution of {inference_res}, this can cause a large drop in performance of the model"
                    )

            if not math.isclose(
                abs(f.transform.a), inference_res, rel_tol=1e-5
            ) or not math.isclose(abs(f.transform.e), inference_res, rel_tol=1e-5):
                warn(
                    f"Raster resolution: {f.transform.a}:{f.transform.e} does not match passed inference res of: {inference_res} , resampling..."
                )

                opts = gdal.TranslateOptions(
                    format="COG",
                    xRes=inference_res,
                    yRes=inference_res,
                    resampleAlg=gdal.GRA_CubicSpline,
                )

                os.makedirs(name=tmpdir_resample, exist_ok=True)

                tmpFile = os.path.join(tmpdir_resample, str(uuid.uuid4()))

                gdal.Translate(destName=tmpFile, srcDS=inference_path, options=opts)

                inference_path = tmpFile

        dataset = RasterDataset(
            paths=inference_path,
            crs=pyproj.CRS.from_epsg(crs),
            res=inference_res,
            cache=True,
        )

        sampler = GriddedPatchSampler(
            dataset=dataset, size=(512, 512), stride=inference_stride
        )

        loader = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=collate,
        )

        self.model.eval()
        self.model.to(device=device)

        predictions: list[dict] = (
            []
        )  # [ {"masks" : tensor of batch , "bounds" : bounds for tensor along batch dim} ]

        for idx, batch in enumerate(loader):

            with torch.inference_mode(), torch.no_grad():

                stack = batch["images"].to(device=device)

                if self.model_type == "SATLAS":
                    stack /= 255.0

                logits = self.model(stack)

                if self.model_type == "SATLAS":
                    logits = logits[0]

                preds = torch.nn.functional.sigmoid(logits)

                predictions.append(
                    {"masks": preds.detach().cpu().numpy(), "bounds": batch["bounds"]}
                )

        # all done doing inference on a tile now, time to postprocess

        # need to merge overlapping tiles and take avg into one large tensor (maybe don't materialize into mem? - but already done) and also do the postprocessing/threshholding
        # return predictions

        ###  DO MERGING AND PATCH WRITING, WRITE TO TEMP FILES AND THEN HANDLE AS RASTERS

        temp_dirname = str(uuid.uuid4())

        os.makedirs(name=temp_dirname, exist_ok=True)

        for preds in predictions:

            for i in range(0, len(preds["masks"])):

                min_x, _, res_x, _, max_y, res_y = preds["bounds"][i][:6].tolist()

                raster_chip = preds["masks"][i]

                # Construct the Affine transform: from_origin(west, north, xsize, ysize)
                transform = from_origin(
                    west=min_x, north=max_y, xsize=res_x, ysize=res_y
                )

                with rasterio.open(
                    os.path.join(temp_dirname, (str(uuid.uuid4()) + ".tif")),
                    mode="w",
                    transform=transform,
                    driver="GTiff",
                    crs=rasterio.CRS.from_epsg(crs),
                    dtype=np.float32,
                    width=raster_chip.shape[-1],
                    height=raster_chip.shape[-2],
                    nodata=0,
                    count=raster_chip.shape[0],
                ) as f:
                    f.write(arr=raster_chip)

        # now all predicitons written to a temp dir, lets mosaiic them

        chip_paths = Path(temp_dirname).glob("*")

        rasters = [rasterio.open(p, "r") for p in chip_paths]

        merged_raster_sum, sum_transform = merge(
            sources=rasters, method="sum", nodata=0
        )

        count_array, _ = merge(sources=rasters, method="count", nodata=0)

        averaged_raster = np.where(
            count_array > 0,
            np.floor((merged_raster_sum / count_array) + (1 - confidence_thresh)),
            0,
        ).astype(np.uint8)

        averaged_raster = self.postprocess_mask(averaged_raster.squeeze(0))

        """with rasterio.open(
            "foo.tif",
            mode="w",
            transform=sum_transform,
            width=averaged_raster.shape[-1],
            height=averaged_raster.shape[-2],
            nodata=0,
            count=averaged_raster.shape[0],
            dtype=np.uint8,
            crs=crs,
        ) as f:
            f.write(averaged_raster)"""

        if os.path.exists(tmpdir_resample):
            shutil.rmtree(tmpdir_resample)

        if os.path.exists(temp_dirname):
            shutil.rmtree(temp_dirname)

        # so now we have the raster mask, lets turn it into a bunch of vecotr shapes

        gdf = vectorize_mask(
            mask=averaged_raster,
            transform=sum_transform,
            mask_value=1,
            simplify_tolerance=abs(sum_transform.a),
            min_poly_size=min_poly_size,
            max_poly_size=max_poly_size,
            crs=crs,
        )

        if gdf is None:
            return None

        if output_path is not None:
            gdf.to_file(output_path)

        return gdf
