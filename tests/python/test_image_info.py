"""
The size and the pixel type of images read from them (pycuampcor.image_info): HDF5 datasets,
GDAL rasters, and raw files described by GDAL metadata
"""

import os

import numpy as np
import pytest

import pycuampcor
from pycuampcor.options import DataType

SHAPE = (30, 40)


def raw_file(path, dtype):
    """A raw file of SHAPE pixels of dtype"""
    np.zeros(SHAPE, dtype).tofile(path)
    return str(path)


def raw_vrt(fname, gdal_type, size):
    """Describe the raw file fname with a .vrt next to it"""
    with open(fname + ".vrt", "w") as f:
        f.write(f'<VRTDataset rasterXSize="{SHAPE[1]}" rasterYSize="{SHAPE[0]}">\n'
                f'  <VRTRasterBand dataType="{gdal_type}" band="1" subClass="VRTRawRasterBand">\n'
                f'    <SourceFilename relativeToVRT="1">{os.path.basename(fname)}</SourceFilename>\n'
                f'    <ImageOffset>0</ImageOffset><PixelOffset>{size}</PixelOffset>'
                f'<LineOffset>{size * SHAPE[1]}</LineOffset>\n'
                '  </VRTRasterBand>\n</VRTDataset>\n')


@pytest.mark.skipif(not pycuampcor.has_hdf5, reason="pycuampcor is built without HDF5")
def test_hdf5(tmp_path):
    """HDF5 datasets: complex64 and float32, by the name or the hdf5 reader; other types an error"""
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "images.h5"
    with h5py.File(path, "w") as f:
        f["/a/slc"] = np.zeros(SHAPE, np.complex64)
        f["/a/amp"] = np.zeros(SHAPE, np.float32)
        f["/a/int"] = np.zeros(SHAPE, np.int16)
        f["/a/cube"] = np.zeros((2, *SHAPE), np.float32)
    assert pycuampcor.image_info(f"HDF5:{path}:/a/slc") == (*SHAPE, DataType.COMPLEX64)
    assert pycuampcor.image_info(f"{path}:/a/amp", "hdf5") == (*SHAPE, DataType.FLOAT32)
    with pytest.raises(RuntimeError, match="neither float32 nor complex64"):
        pycuampcor.image_info(f"HDF5:{path}:/a/int")
    with pytest.raises(RuntimeError, match="not two-dimensional"):
        pycuampcor.image_info(f"HDF5:{path}:/a/cube")
    with pytest.raises(RuntimeError, match="Failed to open the HDF5 dataset"):
        pycuampcor.image_info(f"HDF5:{path}:/a/missing")


@pytest.mark.skipif(not pycuampcor.has_gdal, reason="pycuampcor is built without GDAL")
def test_gdal(tmp_path):
    """GDAL rasters: a real band of any type is float32, a complex band complex64"""
    gdal = pytest.importorskip("osgeo.gdal")
    gdal.UseExceptions()
    for name, gdal_type, expected in (("amp.tif", gdal.GDT_UInt16, DataType.FLOAT32),
                                      ("slc.tif", gdal.GDT_CInt16, DataType.COMPLEX64)):
        ds = gdal.GetDriverByName("GTiff").Create(str(tmp_path / name), SHAPE[1], SHAPE[0], 1, gdal_type)
        ds = None
        assert pycuampcor.image_info(tmp_path / name) == (*SHAPE, expected)
    with pytest.raises(RuntimeError, match="Failed to open the raster"):
        pycuampcor.image_info(str(tmp_path / "missing.tif"))


@pytest.mark.skipif(not pycuampcor.has_gdal, reason="pycuampcor is built without GDAL")
def test_raw_with_metadata(tmp_path):
    """Raw files: the size and type from their .vrt or ENVI .hdr; Float32 or CFloat32 only"""
    slc = raw_file(tmp_path / "ref.slc", np.complex64)
    raw_vrt(slc, "CFloat32", 8)
    assert pycuampcor.image_info(slc) == (*SHAPE, DataType.COMPLEX64)
    amp = raw_file(tmp_path / "amp", np.float32)
    with open(amp + ".hdr", "w") as f:
        f.write(f"ENVI\nsamples = {SHAPE[1]}\nlines = {SHAPE[0]}\nbands = 1\nheader offset = 0\n"
                "file type = ENVI Standard\ndata type = 4\ninterleave = bsq\nbyte order = 0\n")
    assert pycuampcor.image_info(amp, "raw") == (*SHAPE, DataType.FLOAT32)
    ints = raw_file(tmp_path / "ints", np.int16)
    raw_vrt(ints, "Int16", 2)
    with pytest.raises(RuntimeError, match="neither Float32 nor CFloat32"):
        pycuampcor.image_info(ints)


def test_errors(tmp_path):
    """A raw file without metadata, or an unknown reader, is an error"""
    slc = raw_file(tmp_path / "ref.slc", np.complex64)
    with pytest.raises(RuntimeError, match="No size for the raw image"):
        pycuampcor.image_info(slc)
    with pytest.raises(ValueError, match="Unknown image reader"):
        pycuampcor.image_info(slc, "netcdf")
