"""
pycuampcor: amplitude cross-correlation (ampcor) with CPU and CUDA backends

PyCPUAmpcor : the CPU (OpenMP) implementation, always available
PyCuAmpcor  : the CUDA implementation, available if built with CUDA support

Parameters are set as properties, followed by setupParams() and setConstantGrossOffset()
or setVaryingGrossOffset(), or given to the constructor as keyword arguments, e.g.,
PyCPUAmpcor(windowSizeHeight=64, ..., grossOffsetDown=0, grossOffsetAcross=0),
which sets the object up to run. create(use_gpu=None, **params) chooses the implementation:
the CUDA one if available (or use_gpu=True), else the CPU one. window_grid(...) computes the
grid of the windows in an image (the first pixel and the number of windows, as in ISCE2 and isce3),
and layer_grid(...) the common grid of several layers (as in the isce3 offsets product);
create_layers(...) creates the objects of several layers on their common grid, and
run_layers(...) runs them together, loading each chunk of the images once.

Options (e.g., workflow, derampMethod) are integer enums of pycuampcor.options
(e.g., Workflow), set by the member, the integer value or the name (e.g., "one_pass").

Images are raw binary files, 2D datasets in HDF5 files named as HDF5:<file>:<dataset> if
built with HDF5 support (has_hdf5), or rasters read with GDAL (e.g., GeoTIFF; the first band,
converted to the pixel type of the image) if built with GDAL support (has_gdal). The reader of
each image is chosen by its name (referenceImageReader/secondaryImageReader = "auto", default:
hdf5 for HDF5:..., gdal for .tif, .tiff, .vrt, raw otherwise) or set to "raw", "hdf5" or "gdal".

The messages written (progress, warnings) are chosen with set_log_level, e.g.,
set_log_level("warning") for the warnings only.
"""

import operator
import os
import sys

from ._version import __version__
from .options import (Algorithm, DataType, DerampAxis, DerampMethod, LogLevel,
                      OversamplingMethod, Workflow, _to_flag)
from . import _cpu
from ._cpu import PyCPUAmpcor, has_gdal, has_hdf5, image_info

try:
    from . import _cuda
    from ._cuda import PyCuAmpcor
    has_cuda = True
except ImportError:
    has_cuda = False


def set_log_level(level):
    """
    Set the level of the messages written by pycuampcor (both backends)

    level: LogLevel, its integer value or its name: 'quiet', 'warning' (to stderr),
        'info' (and progress, to stdout; default) or 'debug'
    """
    level = int(LogLevel.from_value(level))
    _cpu._set_log_level(level)
    if has_cuda:
        _cuda._set_log_level(level)


def get_log_level():
    """The level of the messages written by pycuampcor (LogLevel)"""
    return LogLevel(_cpu._get_log_level())


def gpu_available(device_id=0):
    """
    Whether the CUDA implementation is available with the GPU device_id

    device_id: the CUDA device (deviceID), among those visible (CUDA_VISIBLE_DEVICES)
    """
    if not has_cuda:
        return False
    try:
        return any(d["id"] == device_id for d in PyCuAmpcor.device_list())
    except RuntimeError:
        # no driver or no device
        return False


def _ampcor_class(use_gpu, device_id):
    """The class of the implementation chosen by use_gpu (see create)"""
    if use_gpu is None:
        use_gpu = gpu_available(device_id)
    elif _to_flag(use_gpu):
        if not has_cuda:
            raise ValueError("use_gpu: pycuampcor is built without CUDA support")
        if not gpu_available(device_id):
            raise ValueError(f"use_gpu: the GPU deviceID {device_id} is not available")
    return PyCuAmpcor if use_gpu else PyCPUAmpcor


def _constant(value):
    """The integer value of a constant gross offset, or None if varying (a sequence)"""
    try:
        return operator.index(value)
    except TypeError:
        return None


def _image_parameters(cls, params):
    """
    The parameters with the missing image sizes and pixel types read from the images named
    (image_info): the sizes must be read if not given; the type is read if not given and
    readable, else the default (complex64)
    """
    params = dict(params)
    defaults = cls()
    for role in ("reference", "secondary"):
        keys = {k: f"{role}Image{k}" for k in ("Height", "Width", "DataType")}
        missing = [k for k, key in keys.items() if key not in params]
        name = params.get(f"{role}ImageName")
        if not missing or not name:
            continue
        reader = params.get(f"{role}ImageReader", getattr(defaults, f"{role}ImageReader"))
        try:
            height, width, data_type = image_info(name, reader)
        except RuntimeError:
            if missing == ["DataType"]:
                continue  # the sizes given: the default type
            raise
        info = dict(Height=height, Width=width, DataType=data_type)
        for k in missing:
            params[keys[k]] = info[k]
    return params


def _grid_parameters(cls, params, margin):
    """
    The parameters with the missing start pixels and numbers of windows computed by window_grid
    (the margin raised by a constant gross offset), if the size of the reference image is known
    """
    keys = (("referenceStartPixelDownStatic", "referenceStartPixelAcrossStatic"),
            ("numberWindowDown", "numberWindowAcross"))
    if (all(key in params for pair in keys for key in pair)
            or not all(key in params for key in ("referenceImageHeight", "referenceImageWidth"))):
        return params
    defaults = cls()
    value = lambda key: params.get(key, getattr(defaults, key))
    gross = [_constant(params.get(key, 0)) for key in ("grossOffsetDown", "grossOffsetAcross")]
    grid = window_grid(
        value("referenceImageHeight"), value("referenceImageWidth"),
        (value("windowSizeHeight"), value("windowSizeWidth")),
        (value("halfSearchRangeDown"), value("halfSearchRangeAcross")),
        (value("skipSampleDown"), value("skipSampleAcross")), margin=margin,
        start=tuple(params.get(key) for key in keys[0]),
        number=tuple(params.get(key) for key in keys[1]),
        gross=tuple(g or 0 for g in gross))
    return dict(params, **grid)


def create(use_gpu=None, margin=0, output_headers=False, **params):
    """
    Create an ampcor object of the CUDA (PyCuAmpcor) or the CPU (PyCPUAmpcor) implementation, set
    up to run

    use_gpu: True for the CUDA implementation (a ValueError if it is not built or the GPU deviceID
        is not available), False for the CPU implementation, or None (default) for the CUDA
        implementation if available with the GPU deviceID, else the CPU implementation
        (the convention of the isce3 option gpu_enabled)
    margin: the pixels left at the edges of the reference image besides the search range, for
        the grid of the windows if not given (see below; default 0)
    output_headers: whether to write the ENVI headers of the outputs (write_headers), for GDAL
    params: the parameters, as keyword arguments named as the properties (e.g., deviceID=0,
        windowSizeHeight=64, nThreads=8), with the gross offsets grossOffsetDown and
        grossOffsetAcross, as for the constructors; the parameters of the other implementation
        (e.g., nStreams for the CPU) are ignored by it

    Missing parameters are computed:
    - the sizes of the images named (e.g., referenceImageHeight, referenceImageWidth), and their
      pixel types (referenceImageDataType) if readable, from the images (image_info): HDF5
      datasets, GDAL rasters, or raw files with GDAL metadata;
    - the grid of the windows (referenceStartPixelDownStatic, referenceStartPixelAcrossStatic,
      numberWindowDown, numberWindowAcross), each not given, by window_grid if the size of the
      reference image is known: after the margin and the search range, the margin raised to the
      largest constant gross offset.

    Returns the PyCuAmpcor or PyCPUAmpcor object
    """
    cls = _ampcor_class(use_gpu, operator.index(params.get("deviceID", 0)))
    params = _grid_parameters(cls, _image_parameters(cls, params), margin)
    ampcor = cls(**params)
    if output_headers:
        write_headers(ampcor)
    return ampcor


# the parameters of the grid of the windows, common to the layers
GRID_PARAMETERS = ("referenceStartPixelDownStatic", "referenceStartPixelAcrossStatic",
                   "numberWindowDown", "numberWindowAcross", "skipSampleDown", "skipSampleAcross")


def create_layers(layers, use_gpu=None, margin=0, output_headers=False, **common):
    """
    Create the ampcor objects of several layers (e.g., window sizes and search ranges) sharing the
    images and the grid of the windows, set up to run together (run_layers), as the layers of the
    isce3 offsets product

    layers: the parameters of each layer (a list of dicts, named as the properties), e.g., the
        window sizes, the search ranges and the output files; not those of the grid (the start
        pixels, the numbers of windows and the skips)
    use_gpu, margin, output_headers: as for create
    common: the parameters of all layers (as for create), e.g., the images, the skips, the gross
        offsets

    The missing image sizes and types are read from the images, and the missing parameters of
    the grid are computed by layer_grid: the grid of the smallest window and search range, after
    the margin (raised to the largest constant gross offset), the windows of each layer centered
    on it.

    Returns the PyCuAmpcor or PyCPUAmpcor objects (a list)
    """
    if not layers:
        raise ValueError("create_layers: no layer")
    for k, layer in enumerate(layers):
        shared = [key for key in GRID_PARAMETERS if key in layer]
        if shared:
            raise ValueError(f"create_layers: layer {k} sets {', '.join(shared)}, common to all "
                             "layers (give it with the common parameters)")
    cls = _ampcor_class(use_gpu, operator.index(common.get("deviceID", 0)))
    common = _image_parameters(cls, common)
    defaults = cls()
    value = lambda params, key: params.get(key, getattr(defaults, key))
    params = [dict(common, **layer) for layer in layers]
    grid_keys = GRID_PARAMETERS[:4]
    if all(key in common for key in grid_keys):
        grids = [{}] * len(params)
    else:
        gross = [_constant(common.get(key, 0)) for key in ("grossOffsetDown", "grossOffsetAcross")]
        grids = layer_grid(
            value(common, "referenceImageHeight"), value(common, "referenceImageWidth"),
            [(value(p, "windowSizeHeight"), value(p, "windowSizeWidth")) for p in params],
            [(value(p, "halfSearchRangeDown"), value(p, "halfSearchRangeAcross")) for p in params],
            (value(common, "skipSampleDown"), value(common, "skipSampleAcross")), margin=margin,
            start=tuple(common.get(key) for key in grid_keys[:2]),
            number=tuple(common.get(key) for key in grid_keys[2:]),
            gross=tuple(g or 0 for g in gross))
    objects = [cls(**dict(p, **grid)) for p, grid in zip(params, grids)]
    if output_headers:
        for ampcor in objects:
            write_headers(ampcor)
    return objects


def run_layers(objects):
    """
    Run the ampcor objects of several layers together (e.g., from create_layers), loading each
    chunk of the images once for all layers, and write their outputs
    """
    if not objects:
        raise ValueError("run_layers: no layer")
    cls = type(objects[0])
    if any(type(ampcor) is not cls for ampcor in objects):
        raise ValueError("run_layers: the layers must be of the same implementation")
    cls.runAmpcorLayers(list(objects))


# the outputs: the parameter of the file name, and the names of the bands
OUTPUTS = {"offsetImageName": ("down", "across"), "grossOffsetImageName": ("down", "across"),
           "snrImageName": ("snr",), "covImageName": ("down variance", "across variance", "covariance"),
           "peakValueImageName": ("correlation peak",)}


def write_raw_header(fname, width, length, bands, double=False, band_names=None, vrt=False):
    """
    Write the ENVI header (fname.hdr), and optionally a VRT (fname.vrt), of a raw band-interleaved
    by pixel (BIP) image of float32 (or float64 if double) in the native byte order, for GDAL

    fname: the raw file
    width, length, bands: the numbers of columns, lines and bands
    band_names: the names of the bands (optional)
    """
    size = 8 if double else 4
    little = sys.byteorder == "little"
    names = f"band names = {{{', '.join(band_names)}}}\n" if band_names else ""
    with open(fname + ".hdr", "w") as f:
        f.write("ENVI\n"
                "description = {pycuampcor offsets}\n"
                f"samples = {width}\nlines = {length}\nbands = {bands}\n"
                "header offset = 0\nfile type = ENVI Standard\n"
                f"data type = {5 if double else 4}\ninterleave = bip\n"
                f"byte order = {0 if little else 1}\n{names}")
    if not vrt:
        return
    vrt_bands = "".join(
        f'  <VRTRasterBand dataType="{"Float64" if double else "Float32"}" band="{b + 1}" subClass="VRTRawRasterBand">\n'
        f"    <SourceFilename relativeToVRT=\"1\">{os.path.basename(fname)}</SourceFilename>\n"
        f"    <ByteOrder>{'LSB' if little else 'MSB'}</ByteOrder>\n"
        f"    <ImageOffset>{b * size}</ImageOffset>\n"
        f"    <PixelOffset>{bands * size}</PixelOffset>\n"
        f"    <LineOffset>{bands * size * width}</LineOffset>\n"
        f"  </VRTRasterBand>\n" for b in range(bands))
    with open(fname + ".vrt", "w") as f:
        f.write(f'<VRTDataset rasterXSize="{width}" rasterYSize="{length}">\n{vrt_bands}</VRTDataset>\n')


def write_headers(ampcor, vrt=False):
    """
    Write the ENVI headers (and optionally VRTs) of the outputs of an ampcor object (its numbers of
    windows, its precision), so that GDAL reads them; the outputs not named are skipped. The
    headers may be written before the run.
    """
    for key, band_names in OUTPUTS.items():
        fname = getattr(ampcor, key)
        if fname:
            write_raw_header(fname, ampcor.numberWindowAcross, ampcor.numberWindowDown,
                             len(band_names), ampcor.isDoublePrecision(), band_names, vrt)


def window_grid(height, width, window, search, skip, margin=0, start=(None, None),
                end=(None, None), number=(None, None), gross=(0, 0)):
    """
    The grid of the reference windows in an image: the first pixel of the first window and the
    number of windows, down and across

    height, width: the size of the reference image (referenceImageHeight, referenceImageWidth)
    window: the size of the reference windows, (windowSizeHeight, windowSizeWidth)
    search: the half search range, (halfSearchRangeDown, halfSearchRangeAcross)
    skip: the distance between neighboring windows, (skipSampleDown, skipSampleAcross)
    margin: the pixels left at the edges of the image besides the search range (default 0),
        raised to the largest constant gross offset
    start: the first pixel of the first window, (down, across); None (default) for after the
        margin and the search range
    end: the pixel after the windows, (down, across); None (default) for before the search range
        and the margin at the end of the image
    number: the number of windows, (down, across); None (default) for the windows between start
        and end: (end - start - window) // skip, as in ISCE2 (cuDenseOffsets.py) and isce3
        (dense_offsets, offsets_product), which may leave room for one more window at the end

    gross: the constant gross offset, (down, across) (default (0, 0)), raising the margin in both
        directions to max(margin, |down|, |across|), as in ISCE2 and isce3

    Each of start, end and number may be None for one direction only, e.g., (100, None).

    Returns the parameters referenceStartPixelDownStatic, referenceStartPixelAcrossStatic,
    numberWindowDown and numberWindowAcross (a dict), e.g., for PyCPUAmpcor(**grid, ...); a
    ValueError if the number of windows is not positive (by default, with fewer than window + skip
    pixels between start and end)
    """
    margin = max(margin, abs(gross[0]), abs(gross[1]))
    grid = {}
    for k, (direction, size) in enumerate((("Down", height), ("Across", width))):
        first = margin + search[k] if start[k] is None else start[k]
        if number[k] is None:
            last = size - margin - search[k] if end[k] is None else end[k]
            count = (last - first - window[k]) // skip[k]
            if count <= 0:
                raise ValueError(
                    f"window_grid: no windows {direction.lower()}: {last - first} pixels between the "
                    f"first pixel {first} and the end {last} (image size {size}, search range "
                    f"{search[k]}, margin {margin}); the windows need window + skip = "
                    f"{window[k] + skip[k]} pixels at least ((end - start - window) // skip, as in "
                    "ISCE2 and isce3)")
        else:
            count = number[k]
            if count <= 0:
                raise ValueError(f"window_grid: the number of windows {direction.lower()} is not "
                                 f"positive ({count})")
        grid[f"referenceStartPixel{direction}Static"] = first
        grid[f"numberWindow{direction}"] = count
    return grid


def layer_grid(height, width, windows, searches, skip, margin=0, start=(None, None),
               end=(None, None), number=(None, None), gross=(0, 0)):
    """
    The common grid of several layers (e.g., window sizes) in an image, as in the isce3 offsets
    product: the grid of window_grid for the smallest window and the smallest search range
    (each direction), and each layer's windows centered on it

    windows: the window size of each layer, [(windowSizeHeight, windowSizeWidth), ...]
    searches: the half search range of each layer, [(halfSearchRangeDown, halfSearchRangeAcross),
        ...]
    the others: as for window_grid (start is the first pixel of the smallest windows)

    The window of a layer of size w starts at start + min(w)//2 - w//2 (each direction): the
    centers of the windows of all layers are on the grid of the smallest windows (to the pixel).

    Returns the parameters referenceStartPixelDownStatic, referenceStartPixelAcrossStatic,
    numberWindowDown and numberWindowAcross of each layer (a list of dicts)
    """
    if not windows or len(windows) != len(searches):
        raise ValueError("layer_grid: give the window size and the search range of each layer "
                         f"({len(windows)} windows, {len(searches)} search ranges)")
    smallest = tuple(min(w[k] for w in windows) for k in (0, 1))
    grid = window_grid(height, width, smallest, tuple(min(s[k] for s in searches) for k in (0, 1)),
                       skip, margin=margin, start=start, end=end, number=number, gross=gross)
    grids = []
    for w in windows:
        layer = dict(grid)
        for k, direction in enumerate(("Down", "Across")):
            layer[f"referenceStartPixel{direction}Static"] += smallest[k] // 2 - w[k] // 2
        grids.append(layer)
    return grids
