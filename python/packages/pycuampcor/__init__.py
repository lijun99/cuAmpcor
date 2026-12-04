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
and layer_grid(...) the common grid of several layers (as in the isce3 offsets product).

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


def create(use_gpu=None, **params):
    """
    Create an ampcor object of the CUDA (PyCuAmpcor) or the CPU (PyCPUAmpcor) implementation

    use_gpu: True for the CUDA implementation (a ValueError if it is not built or the GPU deviceID
        is not available), False for the CPU implementation, or None (default) for the CUDA
        implementation if available with the GPU deviceID, else the CPU implementation
        (the convention of the isce3 option gpu_enabled)
    params: the parameters, as keyword arguments named as the properties (e.g., deviceID=0,
        windowSizeHeight=64, nThreads=8), with the gross offsets grossOffsetDown and
        grossOffsetAcross, as for the constructors: the object is then set up to run; the
        parameters of the other implementation (e.g., nStreams for the CPU) are ignored by it

    Returns the PyCuAmpcor or PyCPUAmpcor object
    """
    device_id = operator.index(params.get("deviceID", 0))
    if use_gpu is None:
        use_gpu = gpu_available(device_id)
    elif _to_flag(use_gpu):
        if not has_cuda:
            raise ValueError("use_gpu: pycuampcor is built without CUDA support")
        if not gpu_available(device_id):
            raise ValueError(f"use_gpu: the GPU deviceID {device_id} is not available")
    cls = PyCuAmpcor if use_gpu else PyCPUAmpcor
    return cls(**params)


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
