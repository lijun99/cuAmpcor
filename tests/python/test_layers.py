"""
Several layers (e.g., window sizes) run together with runAmpcorLayers, sharing the loaded chunks
"""

import numpy as np
import pytest

import pycuampcor
from conftest import (OUTPUT_PARAMS, ampcor_params, configure_ampcor, make_images, read_outputs,
                      run_ampcor)

N = 512
SHAPE = (N, N)
SHIFT = (1.3, -2.6)
N_WINDOWS = (11, 13)
SKIP = 32
# window sizes and search ranges of the layers
LAYERS = [dict(windowSizeHeight=32, windowSizeWidth=32, halfSearchRangeDown=8, halfSearchRangeAcross=8),
          dict(windowSizeHeight=48, windowSizeWidth=64, halfSearchRangeDown=12, halfSearchRangeAcross=10),
          dict(windowSizeHeight=64, windowSizeWidth=64, halfSearchRangeDown=10, halfSearchRangeAcross=16)]


@pytest.fixture(scope="module")
def images(tmp_path_factory):
    """A pair of synthetic images with a known shift"""
    return make_images(tmp_path_factory.mktemp("images"), SHAPE, SHIFT)


def layer_kwargs(layer, margin=0):
    """The windows of all layers centered on a common grid (as in isce3 offsets_product);
    the larger windows start before the image with margin=0"""
    start = []
    for axis, window, search in (("Height", "windowSizeHeight", "halfSearchRangeDown"),
                                 ("Width", "windowSizeWidth", "halfSearchRangeAcross")):
        wmin = min(lay[window] for lay in LAYERS)
        smin = min(lay[search] for lay in LAYERS)
        start.append(margin + smin + wmin // 2 - layer[window] // 2)
    return dict(n_windows=N_WINDOWS, start=tuple(start), skipSampleDown=SKIP, skipSampleAcross=SKIP,
                **layer)


def gross_offsets(kind):
    """Constant or varying (random, reproducible) gross offsets"""
    if kind == "constant":
        return (2, -1)
    rng = np.random.default_rng(7)
    n = N_WINDOWS[0] * N_WINDOWS[1]
    return rng.integers(-3, 4, n), rng.integers(-3, 4, n)


@pytest.mark.parametrize("workflows", [(0, 0, 0), (1, 1, 1), (0, 1, 0)])
@pytest.mark.parametrize("gross", ["constant", "varying"])
def test_layers_match_separate_runs(impl, workflows, gross, images, tmp_path):
    """Layers run together (runAmpcorLayers) give the results of separate runs"""
    go = gross_offsets(gross)
    kwargs = [dict(layer_kwargs(layer), workflow=wf, gross_offset=go) for layer, wf in zip(LAYERS, workflows)]
    separate = [run_ampcor(impl, images, SHAPE, tmp_path / f"separate{k}", **kw) for k, kw in enumerate(kwargs)]

    layers = [configure_ampcor(impl, images, SHAPE, tmp_path / f"layer{k}", **kw)[0] for k, kw in enumerate(kwargs)]
    type(layers[0]).runAmpcorLayers(layers)

    for k, expected in enumerate(separate):
        out = read_outputs(tmp_path / f"layer{k}", N_WINDOWS, layers[k].isDoublePrecision())
        for name in expected:
            np.testing.assert_array_equal(out[name], expected[name], err_msg=f"layer {k} {name}")
    # offsets (plus gross offsets) of windows fully inside the image are correct for all layers
    go = np.stack(np.broadcast_arrays(*[np.reshape(g, N_WINDOWS) if np.ndim(g) else g for g in go]), axis=-1)
    for k in range(len(LAYERS)):
        err = (separate[k]["dense_offsets"] + go - np.array(SHIFT))[2:-2, 2:-2]
        assert np.all(np.abs(err) < 0.1), k


def test_layers_errors(impl, images, tmp_path):
    """Invalid layers (none, different numbers of windows or windows per chunk, the same output files) raise errors"""
    def layer(k, **kw):
        """The k-th layer, configured with the keyword arguments kw"""
        return configure_ampcor(impl, images, SHAPE, tmp_path / f"layer{k}", **dict(layer_kwargs(LAYERS[k]), **kw))[0]

    cls = type(layer(0))
    with pytest.raises(ValueError, match="No layers"):
        cls.runAmpcorLayers([])
    with pytest.raises(ValueError, match="same numbers of windows"):
        cls.runAmpcorLayers([layer(0), layer(1, n_windows=(N_WINDOWS[0], N_WINDOWS[1] - 1))])
    with pytest.raises(ValueError, match="same numbers of windows"):
        cls.runAmpcorLayers([layer(0), layer(1, numberWindowAcrossInChunk=3)])
    # both layers write to the same files
    a = configure_ampcor(impl, images, SHAPE, tmp_path / "same", **layer_kwargs(LAYERS[0]))[0]
    b = configure_ampcor(impl, images, SHAPE, tmp_path / "same", **layer_kwargs(LAYERS[1]))[0]
    with pytest.raises(ValueError, match="used more than once"):
        cls.runAmpcorLayers([a, b])


def test_create_layers(impl, images, tmp_path):
    """create_layers: the layers on their common grid (layer_grid, as the isce3 offsets product),
    run together by run_layers, give the results of the layers configured one by one"""
    grid_keys = ("referenceStartPixelDownStatic", "referenceStartPixelAcrossStatic",
                 "numberWindowDown", "numberWindowAcross")
    # the common parameters: the test parameters without the grid, the layer and the outputs
    exclude = set(grid_keys) | set(LAYERS[0]) | set(OUTPUT_PARAMS.values())
    common = {k: v for k, v in ampcor_params(images, SHAPE, tmp_path).items() if k not in exclude}
    common.update(skipSampleDown=SKIP, skipSampleAcross=SKIP)
    # the outputs of each layer
    outputs = []
    for n in range(len(LAYERS)):
        (tmp_path / f"layer{n}").mkdir()
        outputs.append({key: str(tmp_path / f"layer{n}" / name) for name, key in OUTPUT_PARAMS.items()})
    margin = 5
    layers = pycuampcor.create_layers([dict(layer, **out) for layer, out in zip(LAYERS, outputs)],
                                      use_gpu=impl == "gpu", margin=margin, grossOffsetDown=2,
                                      grossOffsetAcross=-1, **common)
    expected_grids = pycuampcor.layer_grid(
        N, N, [(l["windowSizeHeight"], l["windowSizeWidth"]) for l in LAYERS],
        [(l["halfSearchRangeDown"], l["halfSearchRangeAcross"]) for l in LAYERS], (SKIP, SKIP),
        margin=margin, gross=(2, -1))
    assert [{k: getattr(a, k) for k in grid_keys} for a in layers] == expected_grids
    pycuampcor.run_layers(layers)

    for k, (layer, grid) in enumerate(zip(LAYERS, expected_grids)):
        n = (grid["numberWindowDown"], grid["numberWindowAcross"])
        expected = run_ampcor(impl, images, SHAPE, tmp_path / f"separate{k}", n_windows=n,
                              start=(grid["referenceStartPixelDownStatic"],
                                     grid["referenceStartPixelAcrossStatic"]),
                              gross_offset=(2, -1), skipSampleDown=SKIP, skipSampleAcross=SKIP,
                              **layer)
        out = read_outputs(tmp_path / f"layer{k}", n, layers[k].isDoublePrecision())
        for name in expected:
            np.testing.assert_array_equal(out[name], expected[name], err_msg=f"layer {k} {name}")

    with pytest.raises(ValueError, match="common to all layers"):
        pycuampcor.create_layers([dict(LAYERS[0], skipSampleDown=16)], use_gpu=False, **common)
    with pytest.raises(ValueError, match="same implementation"):
        pycuampcor.run_layers([pycuampcor.PyCPUAmpcor(), object()])
