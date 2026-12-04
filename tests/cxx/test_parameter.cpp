/**
 * @file  test_parameter.cpp
 * @brief Tests for the parameters: derived sizes, window/chunk starting pixels and setup checks
 */

#include "test_util.h"

#include <algorithm>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace pycuampcor::PYCUAMPCOR_BACKEND::test {

/**
 * Set the window sizes, search ranges and numbers of windows of the tests
 */
static void setWindows(Parameter &p)
{
    p.windowSizeWidthRaw = 64;
    p.windowSizeHeightRaw = 32;
    p.halfSearchRangeDownRaw = 20;
    p.halfSearchRangeAcrossRaw = 10;
    p.rawDataOversamplingFactor = 2;
    p.zoomWindowSize = 16;
    p.corrSurfaceOverSamplingFactor = 16;
    p.numberWindowDown = 3;
    p.numberWindowAcross = 4;
    p.numberWindowDownInChunk = 1;
    p.numberWindowAcrossInChunk = 1;
}

TEST(ParameterTest, TwoPassSizes)
{
    Parameter p;
    setWindows(p);
    p.workflow = Workflow::TwoPass;
    setupParameters(p);
    EXPECT_EQ(p.corrZoomWindowSize, 16);
    EXPECT_EQ(p.halfZoomWindowSizeRaw, 4);
    EXPECT_EQ(p.windowSizeWidth, 128);
    EXPECT_EQ(p.windowSizeHeight, 64);
    EXPECT_EQ(p.searchWindowSizeWidthRaw, 64 + 2*10);
    EXPECT_EQ(p.searchWindowSizeHeightRaw, 32 + 2*20);
    EXPECT_EQ(p.searchWindowSizeWidthRawZoomIn, 64 + 2*4);
    EXPECT_EQ(p.searchWindowSizeHeightRawZoomIn, 32 + 2*4);
    EXPECT_EQ(p.searchWindowSizeWidth, (64 + 2*4)*2);
    EXPECT_EQ(p.searchWindowSizeHeight, (32 + 2*4)*2);
    EXPECT_EQ(p.secondaryLoadingOffsetDown, -20);
    EXPECT_EQ(p.secondaryLoadingOffsetAcross, -10);
    EXPECT_EQ(p.numberWindows, 12);
}

TEST(ParameterTest, TwoPassZoomWindowLimitedBySearchRange)
{
    Parameter p;
    setWindows(p);
    p.halfSearchRangeAcrossRaw = 3;
    p.workflow = Workflow::TwoPass;
    setupParameters(p);
    // min(half search range)*2*oversampling
    EXPECT_EQ(p.corrZoomWindowSize, 3*2*2);
    // the input is kept: a larger search range uses the whole zoom window again
    EXPECT_EQ(p.zoomWindowSize, 16);
    p.halfSearchRangeAcrossRaw = 10;
    setupParameters(p);
    EXPECT_EQ(p.corrZoomWindowSize, 16);
}

TEST(ParameterTest, TwoPassZoomWindowMultipleOfOversampling)
{
    // the zoom window is the correlation surface of the oversampled windows, searched over
    // halfZoomWindowSizeRaw raw pixels each way: rounded down to a multiple of
    // 2*rawDataOversamplingFactor, and at least that
    Parameter p;
    setWindows(p);
    p.workflow = Workflow::TwoPass;
    const struct { int zoom, factor, used; } cases[] = {
        {10, 2, 8}, {15, 2, 12}, {16, 3, 12}, {17, 3, 12}, {3, 2, 4}, {12, 3, 12}};
    for (const auto &c : cases) {
        p.zoomWindowSize = c.zoom;
        p.rawDataOversamplingFactor = c.factor;
        setupParameters(p);
        EXPECT_EQ(p.corrZoomWindowSize, c.used) << "zoom " << c.zoom << ", factor " << c.factor;
        EXPECT_EQ(p.corrZoomWindowSize, 2*p.halfZoomWindowSizeRaw*c.factor);
        // the size of the surface oversampled (the correlation surface without its last row)
        EXPECT_EQ(p.searchWindowSizeWidth - p.windowSizeWidth, p.corrZoomWindowSize);
        EXPECT_EQ(p.searchWindowSizeHeight - p.windowSizeHeight, p.corrZoomWindowSize);
        // the input is kept
        EXPECT_EQ(p.zoomWindowSize, c.zoom);
    }
}

TEST(ParameterTest, OnePassSizes)
{
    Parameter p;
    setWindows(p);
    p.workflow = Workflow::OnePass;
    setupParameters(p);
    const int halfZoom = 16/(2*2);
    EXPECT_EQ(p.halfZoomWindowSizeRaw, halfZoom);
    // the search range is extended by the zoom-in window (the input is kept)
    EXPECT_EQ(p.halfSearchRangeDownRaw, 20);
    EXPECT_EQ(p.halfSearchRangeAcrossRaw, 10);
    const int sw = 64 + 2*(10 + halfZoom), sh = 32 + 2*(20 + halfZoom);
    EXPECT_EQ(p.searchWindowSizeWidthRaw, sw);
    EXPECT_EQ(p.searchWindowSizeHeightRaw, sh);
    EXPECT_EQ(p.windowSizeWidthRawEnlarged, sw);
    EXPECT_EQ(p.windowSizeHeightRawEnlarged, sh);
    EXPECT_EQ(p.searchWindowSizeWidth, 2*sw);
    EXPECT_EQ(p.searchWindowSizeHeight, 2*sh);
    EXPECT_EQ(p.corrWindowSize.x, 2*sh - 64 + 1);
    EXPECT_EQ(p.corrWindowSize.y, 2*sw - 128 + 1);
    EXPECT_EQ(p.corrZoomInSize.x, 17);
    EXPECT_EQ(p.corrZoomInSize.y, 17);
    EXPECT_EQ(p.corrZoomInOversampledSize.x, 17*16);
    // search +/- 1 raw pixel around the center of the oversampled zoom-in surface
    const int totalOS = 2*16;
    EXPECT_EQ(p.corrZoomInOversampledSearchStart.x, 16*16/2 - totalOS);
    EXPECT_EQ(p.corrZoomInOversampledSearchRange.x, 2*totalOS);
    EXPECT_EQ(p.referenceLoadingOffsetDown, -(20 + halfZoom));
    EXPECT_EQ(p.referenceLoadingOffsetAcross, -(10 + halfZoom));
}

TEST(ParameterTest, OnePassZoomWindowAtLeastOversampling)
{
    // the sub-pixel peak search (one raw pixel each way around the center of the zoom-in surface)
    // stays within the oversampled zoom-in surface: the zoom window is at least
    // 2*rawDataOversamplingFactor
    Parameter p;
    setWindows(p);
    p.workflow = Workflow::OnePass;
    for (const int factor : {1, 2, 3, 4}) {
        for (int zoom = 0; zoom <= 10; zoom++) {
            p.rawDataOversamplingFactor = factor;
            p.zoomWindowSize = zoom;
            setupParameters(p);
            EXPECT_EQ(p.corrZoomWindowSize, std::max(zoom, 2*factor));
            for (const auto &[start, range, size] : {
                    std::tuple{p.corrZoomInOversampledSearchStart.x, p.corrZoomInOversampledSearchRange.x,
                               p.corrZoomInOversampledSize.x},
                    std::tuple{p.corrZoomInOversampledSearchStart.y, p.corrZoomInOversampledSearchRange.y,
                               p.corrZoomInOversampledSize.y}}) {
                EXPECT_GE(start, 0) << "zoom " << zoom << ", factor " << factor;
                EXPECT_LE(start + range, size) << "zoom " << zoom << ", factor " << factor;
            }
            EXPECT_EQ(p.zoomWindowSize, zoom);
        }
    }
}

TEST(ParameterTest, SetupChecks)
{
    Parameter p;
    setWindows(p);
    // not set up yet
    EXPECT_THROW(p.checkReadyToRun(), std::logic_error);
    EXPECT_THROW(p.setStartPixels(0, 0, 0, 0), std::logic_error);
    setupParameters(p);
    // starting pixels not set
    EXPECT_THROW(p.checkReadyToRun(), std::logic_error);
    p.setStartPixels(30, 20, 0, 0);
    EXPECT_NO_THROW(p.checkReadyToRun());
    // setting up again requires the starting pixels again
    setupParameters(p);
    EXPECT_THROW(p.checkReadyToRun(), std::logic_error);

    Parameter bad;
    setWindows(bad);
    bad.workflow = static_cast<Workflow>(2);
    EXPECT_THROW(setupParameters(bad), std::invalid_argument);
    Parameter empty;
    setWindows(empty);
    empty.numberWindowDown = 0;
    EXPECT_THROW(setupParameters(empty), std::invalid_argument);
    // each input within its range (two negative numbers of windows have a positive product)
    const auto invalid = [](auto set) {
        Parameter q;
        setWindows(q);
        set(q);
        EXPECT_THROW(setupParameters(q), std::invalid_argument);
    };
    invalid([](Parameter &q) { q.numberWindowDown = -2; q.numberWindowAcross = -3; });
    invalid([](Parameter &q) { q.windowSizeWidthRaw = 0; });
    invalid([](Parameter &q) { q.halfSearchRangeDownRaw = -1; q.workflow = Workflow::OnePass; });
    invalid([](Parameter &q) { q.skipSampleAcrossRaw = 0; });
    invalid([](Parameter &q) { q.rawDataOversamplingFactor = 0; });
    invalid([](Parameter &q) { q.corrSurfaceOverSamplingFactor = 0; });
    invalid([](Parameter &q) { q.corrStatWindowSize = 0; });
    invalid([](Parameter &q) { q.nStreams = 0; });
    invalid([](Parameter &q) { q.nThreads = -1; });
    invalid([](Parameter &q) { q.mmapSizeInGB = -1; });
}

TEST(ParameterTest, TwoPassSearchRangeAtLeastOne)
{
    // the second pass searches one raw pixel each way at least, within the first-pass windows
    for (const auto &[down, across] : {std::pair{0, 10}, std::pair{20, 0}, std::pair{-1, 10}}) {
        Parameter p;
        setWindows(p);
        p.workflow = Workflow::TwoPass;
        p.halfSearchRangeDownRaw = down;
        p.halfSearchRangeAcrossRaw = across;
        EXPECT_THROW(setupParameters(p), std::invalid_argument) << down << ", " << across;
        // the one-pass workflow extends the search range by its margin
        p.workflow = Workflow::OnePass;
        if (down >= 0)
            EXPECT_NO_THROW(setupParameters(p)) << down << ", " << across;
    }
    Parameter p;
    setWindows(p);
    p.workflow = Workflow::TwoPass;
    p.halfSearchRangeDownRaw = 1;
    p.halfSearchRangeAcrossRaw = 1;
    EXPECT_NO_THROW(setupParameters(p));
}

// automatic numbers of windows in a chunk (0), limited by the numbers of windows
TEST(ParameterTest, AutoChunkSize)
{
    Parameter p;
    setWindows(p);
    p.numberWindowDown = 1000;
    p.numberWindowAcross = 2;
    p.numberWindowDownInChunk = 0;
    p.numberWindowAcrossInChunk = 0;
    setupParameters(p);
    int down, across;
    defaultWindowsInChunk(p, down, across);
    EXPECT_GE(down, 1);
    EXPECT_GE(across, 1);
    EXPECT_EQ(p.windowsDownInChunk, std::min(down, 1000));
    EXPECT_EQ(p.windowsAcrossInChunk, std::min(across, 2));
    EXPECT_EQ(p.numberChunkDown, (1000 + p.windowsDownInChunk - 1) / p.windowsDownInChunk);
    // the inputs are kept (automatic): a new setup uses the new numbers of windows
    EXPECT_EQ(p.numberWindowDownInChunk, 0);
    EXPECT_EQ(p.numberWindowAcrossInChunk, 0);
    p.numberWindowDown = 1;
    setupParameters(p);
    EXPECT_EQ(p.windowsDownInChunk, 1);

    // explicit values are kept
    Parameter q;
    setWindows(q);
    q.numberWindowDownInChunk = 2;
    q.numberWindowAcrossInChunk = 3;
    setupParameters(q);
    EXPECT_EQ(q.windowsDownInChunk, 2);
    EXPECT_EQ(q.windowsAcrossInChunk, 3);
}

// the starting pixels of windows and chunks (to load from the images)
TEST(ParameterTest, WindowAndChunkPixels)
{
    Parameter p;
    p.workflow = Workflow::TwoPass;
    p.windowSizeWidthRaw = p.windowSizeHeightRaw = 16;
    p.halfSearchRangeDownRaw = p.halfSearchRangeAcrossRaw = 4;
    p.skipSampleDownRaw = p.skipSampleAcrossRaw = 16;
    p.zoomWindowSize = 8;
    p.referenceImageHeight = p.secondaryImageHeight = 100;
    p.referenceImageWidth = p.secondaryImageWidth = 120;
    // windows extending beyond the right edge, and a chunk entirely outside
    p.numberWindowDown = 4;
    p.numberWindowAcross = 8;
    p.numberWindowDownInChunk = 2;
    p.numberWindowAcrossInChunk = 2;
    setupParameters(p);
    const int startD = 10, startA = 50, grossD = 2, grossA = -3;
    p.setStartPixels(startD, startA, grossD, grossA);

    EXPECT_EQ(p.numberChunkDown, 2);
    EXPECT_EQ(p.numberChunkAcross, 4);
    for (int row = 0; row < 4; row++)
        for (int col = 0; col < 8; col++) {
            int i = row*8 + col;
            EXPECT_EQ(p.referenceStartPixelDown[i], startD + row*16);
            EXPECT_EQ(p.referenceStartPixelAcross[i], startA + col*16);
            EXPECT_EQ(p.secondaryStartPixelDown[i], startD + row*16 + grossD - 4);
            EXPECT_EQ(p.secondaryStartPixelAcross[i], startA + col*16 + grossA - 4);
            EXPECT_EQ(p.grossOffsetDown[i], grossD);
            EXPECT_EQ(p.grossOffsetAcross[i], grossA);
        }

    // the first chunk: windows (0-1, 0-1)
    EXPECT_EQ(p.referenceChunkStartPixelDown[0], 10);
    EXPECT_EQ(p.referenceChunkStartPixelAcross[0], 50);
    EXPECT_EQ(p.referenceChunkHeight[0], 16 + 16);
    EXPECT_EQ(p.referenceChunkWidth[0], 16 + 16);
    EXPECT_EQ(p.secondaryChunkStartPixelDown[0], 10 + 2 - 4);
    EXPECT_EQ(p.secondaryChunkStartPixelAcross[0], 50 - 3 - 4);
    EXPECT_EQ(p.secondaryChunkHeight[0], 16 + 24);
    EXPECT_EQ(p.secondaryChunkWidth[0], 16 + 24);

    // chunks are within the image ranges
    for (int c = 0; c < p.numberChunks; c++) {
        EXPECT_GE(p.referenceChunkStartPixelDown[c], 0);
        EXPECT_GE(p.referenceChunkStartPixelAcross[c], 0);
        EXPECT_GE(p.referenceChunkHeight[c], 0);
        EXPECT_GE(p.referenceChunkWidth[c], 0);
        EXPECT_GE(p.secondaryChunkHeight[c], 0);
        EXPECT_GE(p.secondaryChunkWidth[c], 0);
        // non-empty chunks (empty ones are filled with zeros)
        if (p.referenceChunkHeight[c] > 0 && p.referenceChunkWidth[c] > 0) {
            EXPECT_LE(p.referenceChunkStartPixelDown[c] + p.referenceChunkHeight[c], 100) << c;
            EXPECT_LE(p.referenceChunkStartPixelAcross[c] + p.referenceChunkWidth[c], 120) << c;
        }
        if (p.secondaryChunkHeight[c] > 0 && p.secondaryChunkWidth[c] > 0) {
            EXPECT_LE(p.secondaryChunkStartPixelDown[c] + p.secondaryChunkHeight[c], 100) << c;
            EXPECT_LE(p.secondaryChunkStartPixelAcross[c] + p.secondaryChunkWidth[c], 120) << c;
        }
        EXPECT_LE(p.referenceChunkHeight[c], p.maxReferenceChunkHeight);
        EXPECT_LE(p.referenceChunkWidth[c], p.maxReferenceChunkWidth);
    }
    // the third chunk across: windows 4-5 start at 114, 130; clamped at the right edge
    EXPECT_EQ(p.referenceChunkStartPixelAcross[2], 114);
    EXPECT_EQ(p.referenceChunkWidth[2], 120 - 114);
    // the last chunk across: windows 6-7 start at 146, 162, entirely outside
    EXPECT_EQ(p.referenceChunkWidth[3], 0);
    EXPECT_EQ(p.secondaryChunkWidth[3], 0);

    // copies own their arrays
    Parameter q = p;
    q.setStartPixels(0, 0, 0, 0);
    EXPECT_EQ(p.referenceStartPixelAcross[1], startA + 16);
    EXPECT_EQ(q.referenceStartPixelAcross[1], 16);

    // setting up again resizes the arrays to the new number of windows/chunks
    p.numberWindowAcross = 3;
    setupParameters(p);
    EXPECT_EQ(p.referenceStartPixelDown.size(), 4u*3u);
    EXPECT_EQ(p.referenceChunkHeight.size(), 2u*2u);
}

} // namespace
