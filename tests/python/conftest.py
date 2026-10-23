"""
Shared fixtures and helpers for the pycuampcor tests
"""

import functools
import os

import numpy as np
import pytest

import pycuampcor

DATA_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "data", "ampcor"))

# output files (name, number of bands)
OUTPUTS = {"dense_offsets": 2, "gross_offsets": 2, "snr": 1,
           "covariance": 3, "correlation_peak": 1}
# output file name -> ampcor parameter
OUTPUT_PARAMS = {"dense_offsets": "offsetImageName", "gross_offsets": "grossOffsetImageName",
                 "snr": "snrImageName", "covariance": "covImageName",
                 "correlation_peak": "peakValueImageName"}


def gpu_available():
    """Whether the CUDA implementation is built and a device is available"""
    if not pycuampcor.has_cuda:
        return False
    try:
        pycuampcor.PyCuAmpcor.get_sm_count(0)
        return True
    except RuntimeError:
        return False


IMPLS = ["cpu"] + (["gpu"] if gpu_available() else [])


def new_ampcor(impl):
    """Create an ampcor object for the implementation ('cpu' or 'gpu')"""
    return pycuampcor.PyCuAmpcor() if impl == "gpu" else pycuampcor.PyCPUAmpcor()


def make_images(path, shape, shift, noise=0.3, seed=12345, dtype=np.complex64, bandwidth=0.8):
    """
    Create a reference/secondary image pair with a known (sub-pixel) shift

    The reference is band-limited (by default, 80% of the sampling rate, as SAR
    images are oversampled) complex white noise; the secondary is the reference shifted by
    `shift` (down, across) with the Fourier shift theorem, with decorrelation
    noise of relative amplitude `noise`. Real (amplitude) images are written if
    `dtype` is float32.
    """
    rng = np.random.default_rng(seed)
    ny, nx = shape
    noise_ref = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    ky = np.fft.fftfreq(ny)[:, None]
    kx = np.fft.fftfreq(nx)[None, :]
    band = (np.abs(ky) < bandwidth / 2) & (np.abs(kx) < bandwidth / 2)
    spectrum = np.fft.fft2(noise_ref) * band
    ref = np.fft.ifft2(spectrum)
    ramp = np.exp(-2j * np.pi * (ky * shift[0] + kx * shift[1]))
    sec = np.fft.ifft2(spectrum * ramp)
    sec += noise * np.std(sec) * (rng.standard_normal(shape)
                                  + 1j * rng.standard_normal(shape))
    if dtype == np.float32:
        ref, sec = np.abs(ref), np.abs(sec)
    os.makedirs(path, exist_ok=True)
    ref_file = os.path.join(str(path), "reference.slc")
    sec_file = os.path.join(str(path), "secondary.slc")
    ref.astype(dtype).tofile(ref_file)
    sec.astype(dtype).tofile(sec_file)
    return ref_file, sec_file


def ampcor_params(images, shape, outdir, n_windows=None, start=None, **params):
    """
    The default test parameters (python names), updated with `params`

    Parameters
    ----------
    images : (reference, secondary) file names
    shape : (height, width) of the images
    outdir : directory for the outputs (created)
    n_windows : (down, across) number of windows; default: fill the image
    start : (down, across) starting pixel of the first reference window;
        default: the half search range
    params : other ampcor parameters (python names)
    """
    p = dict(windowSizeHeight=32, windowSizeWidth=64,
             halfSearchRangeDown=8, halfSearchRangeAcross=10,
             skipSampleDown=32, skipSampleAcross=32,
             numberWindowDownInChunk=2, numberWindowAcrossInChunk=4,
             rawDataOversamplingFactor=2, derampMethod=1,
             corrStatWindowSize=21, corrSurfaceZoomInWindow=8,
             corrSurfaceOverSamplingMethod=0, corrSurfaceOverSamplingFactor=64)
    p.update(params)

    height, width = shape
    p["referenceImageName"], p["secondaryImageName"] = images
    p["referenceImageHeight"] = p["secondaryImageHeight"] = height
    p["referenceImageWidth"] = p["secondaryImageWidth"] = width

    hs = (p["halfSearchRangeDown"], p["halfSearchRangeAcross"])
    if start is None:
        start = hs
    p["referenceStartPixelDownStatic"], p["referenceStartPixelAcrossStatic"] = start
    if n_windows is None:
        n_windows = ((height - 2 * hs[0] - p["windowSizeHeight"]) // p["skipSampleDown"],
                     (width - 2 * hs[1] - p["windowSizeWidth"]) // p["skipSampleAcross"])
    p["numberWindowDown"], p["numberWindowAcross"] = n_windows

    os.makedirs(outdir, exist_ok=True)
    for name in OUTPUTS:
        p[OUTPUT_PARAMS[name]] = os.path.join(str(outdir), name)
    return p


def configure_ampcor(impl, images, shape, outdir, n_windows=None, start=None,
                     gross_offset=(0, 0), constructor=False, **params):
    """
    Configure ampcor (ready to run) with the default test parameters, updated with `params`

    Parameters
    ----------
    impl : 'cpu' or 'gpu'
    images, shape, outdir, n_windows, start, params : see ampcor_params
    gross_offset : (down, across) constant gross offset, or a pair of arrays
        with varying gross offsets for each window
    constructor : whether to pass the parameters to the constructor (True), or to
        pycuampcor.create ('create'), instead of setting them, calling setupParams
        and setting the gross offsets

    Returns
    -------
    the ampcor object, and the number of windows (down, across)
    """
    p = ampcor_params(images, shape, outdir, n_windows, start, **params)
    n_windows = (p["numberWindowDown"], p["numberWindowAcross"])

    if constructor:
        if constructor == "create":
            create = functools.partial(pycuampcor.create, use_gpu=impl == "gpu")
        else:
            create = pycuampcor.PyCuAmpcor if impl == "gpu" else pycuampcor.PyCPUAmpcor
        ampcor = create(**p, grossOffsetDown=gross_offset[0], grossOffsetAcross=gross_offset[1])
        return ampcor, n_windows

    ampcor = new_ampcor(impl)
    for key, value in p.items():
        setattr(ampcor, key, value)
    ampcor.setupParams()
    if np.isscalar(gross_offset[0]) and np.isscalar(gross_offset[1]):
        ampcor.setConstantGrossOffset(*gross_offset)
    else:
        n = n_windows[0] * n_windows[1]
        ampcor.setVaryingGrossOffset(*[[int(v) for v in np.broadcast_to(go, n)]
                                       for go in gross_offset])
    return ampcor, n_windows


def run_ampcor(impl, images, shape, outdir, **kwargs):
    """
    Run ampcor with the default test parameters (see configure_ampcor)

    Returns
    -------
    dict of output arrays with shape (down, across, bands)
    """
    ampcor, n_windows = configure_ampcor(impl, images, shape, outdir, **kwargs)
    ampcor.runAmpcor()
    return read_outputs(outdir, n_windows, ampcor.isDoublePrecision())


def read_outputs(outdir, n_windows, double=False):
    """Read the output files as arrays with shape (down, across, bands)"""
    dtype = np.float64 if double else np.float32
    return {name: np.fromfile(os.path.join(str(outdir), name), dtype=dtype)
            .reshape(*n_windows, bands)
            for name, bands in OUTPUTS.items()}


@pytest.fixture(params=IMPLS)
def impl(request):
    """The available implementations: 'cpu', and 'gpu' if a device is found"""
    return request.param


needs_gpu = pytest.mark.skipif(not gpu_available(), reason="no CUDA device")
