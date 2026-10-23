/**
 * @file  RunLog.cpp
 * @brief The messages of a run: the settings, the progress with the estimated remaining time,
 *        and the outputs
 */

#include "RunLog.h"
#include "logging.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#ifndef PYCUAMPCOR_VERSION
#define PYCUAMPCOR_VERSION "unknown"
#endif

namespace pycuampcor {

/**
 * The version of pycuampcor
 */
const char *version()
{
    return PYCUAMPCOR_VERSION;
}

/**
 * A duration in seconds as text: "0.21 s" below 10 s, "31 s" below a minute, "4 min 39 s" below
 * an hour, "1 h 02 min" above
 */
std::string formatDuration(double seconds)
{
    char text[32];
    if (seconds < 10)
        std::snprintf(text, sizeof(text), "%.2f s", seconds);
    else if (seconds < 60)
        std::snprintf(text, sizeof(text), "%.0f s", seconds);
    else if (seconds < 3600) {
        const long s = std::lround(seconds);
        std::snprintf(text, sizeof(text), "%ld min %ld s", s / 60, s % 60);
    }
    else {
        const long m = std::lround(seconds / 60);
        std::snprintf(text, sizeof(text), "%ld h %02ld min", m / 60, m % 60);
    }
    return text;
}

namespace {

/// the gross offsets of the windows: "constant (down, across)", or "varying (down min..max,
/// across min..max)", and whether they are added to the offsets
std::string grossOffsetText(const Parameter &p)
{
    const auto &down = p.grossOffsetDown;
    const auto &across = p.grossOffsetAcross;
    std::string text;
    if (down.empty())
        text = "not set";
    else {
        const auto [d0, d1] = std::minmax_element(down.begin(), down.end());
        const auto [a0, a1] = std::minmax_element(across.begin(), across.end());
        if (*d0 == *d1 && *a0 == *a1)
            text = "constant (" + std::to_string(*d0) + ", " + std::to_string(*a0) + ")";
        else
            text = "varying (down " + std::to_string(*d0) + ".." + std::to_string(*d1)
                + ", across " + std::to_string(*a0) + ".." + std::to_string(*a1) + ")";
    }
    if (p.mergeGrossOffset)
        text += ", added to the offsets";
    return text;
}

/// the deramping: the method, and the axis for the complex method
std::string derampText(const Parameter &p)
{
    std::string text = optionName(p.derampMethod);
    if (p.derampMethod == DerampMethod::Complex)
        text += std::string(" (") + optionName(p.derampAxis) + ")";
    return text;
}

/// write an image: its name, size, pixel type and how it is read
void logImage(const char *label, const std::string &name, int height, int width, DataType type,
              const SlcImage &image)
{
    logInfo(label, " image: ", name, ", ", height, " x ", width, " ", optionName(type),
            " (", image.description(), ")");
}

} // namespace

/**
 * Write the settings of a run: the images, the windows and options of each layer, the chunks
 */
void logRunSettings(const std::vector<Parameter *> &params,
                    const SlcImage &reference, const SlcImage &secondary)
{
    const Parameter &param = *params.front();
    const size_t nLayers = params.size();
    logImage("reference", param.referenceImageName, param.referenceImageHeight,
             param.referenceImageWidth, param.referenceImageDataType, reference);
    logImage("secondary", param.secondaryImageName, param.secondaryImageHeight,
             param.secondaryImageWidth, param.secondaryImageDataType, secondary);

    logInfo("windows: ", param.numberWindowDown, " x ", param.numberWindowAcross, " (down x across)",
            nLayers > 1 ? ", " + std::to_string(nLayers) + " layers sharing the image chunks"
                        : std::string());
    for (size_t l = 0; l < nLayers; l++) {
        const Parameter &p = *params[l];
        // the layer label, and an indent of the same width for its second line
        const std::string label = nLayers > 1 ? "layer " + std::to_string(l + 1) + ": " : "";
        const std::string indent = "  " + std::string(label.size(), ' ');
        logInfo("  ", label, p.windowSizeHeightRaw, " x ", p.windowSizeWidthRaw, " pixels every ",
                p.skipSampleDownRaw, " x ", p.skipSampleAcrossRaw, " from (",
                p.referenceStartPixelDown0, ", ", p.referenceStartPixelAcross0, "), search +/-",
                p.halfSearchRangeDownRaw, " x +/-", p.halfSearchRangeAcrossRaw,
                ", gross offset ", grossOffsetText(p));
        logInfo(indent, optionName(p.algorithm), ", ", optionName(p.workflow), " workflow, deramp ",
                derampText(p));
        logInfo(indent, "oversampling: windows x", p.rawDataOversamplingFactor,
                ", correlation surface x", p.corrSurfaceOverSamplingFactor, " (",
                optionName(p.corrSurfaceOverSamplingMethod), ") over ", p.corrZoomWindowSize,
                " x ", p.corrZoomWindowSize);
    }

    const bool automatic = param.numberWindowDownInChunk <= 0 && param.numberWindowAcrossInChunk <= 0;
    logInfo("chunks: ", param.numberChunkDown, " x ", param.numberChunkAcross, " of ",
            param.windowsDownInChunk, " x ", param.windowsAcrossInChunk, " windows (",
            automatic ? "automatic" : "as set", ")");
}

/**
 * Write the outputs of each layer and the time of the run
 */
void logRunOutputs(const std::vector<Parameter *> &params, bool doublePrecision, double seconds)
{
    const size_t nLayers = params.size();
    for (size_t l = 0; l < nLayers; l++) {
        const Parameter &p = *params[l];
        const std::string label = nLayers > 1 ? "layer " + std::to_string(l + 1) + " outputs"
                                              : std::string("outputs");
        // the directory of the outputs, if they share one, written once
        const std::vector<std::string> names = {p.offsetImageName, p.grossOffsetImageName,
            p.snrImageName, p.covImageName, p.peakValueImageName};
        std::string dir = names[0].substr(0, names[0].rfind('/') + 1);
        for (const auto &name : names)
            if (name.compare(0, dir.size(), dir) != 0 || name.find('/', dir.size()) != std::string::npos)
                dir.clear();
        const auto file = [&dir](const std::string &name) { return name.substr(dir.size()); };
        logInfo(label, dir.empty() ? "" : " in " + dir, " (", p.numberWindowDown, " x ",
                p.numberWindowAcross, " windows, ", doublePrecision ? "float64" : "float32", "): ",
                file(names[0]), " (down, across), ", file(names[1]), " (down, across), ",
                file(names[2]), ", ", file(names[3]), " (down variance, across variance, covariance), ",
                file(names[4]));
    }
    logInfo("done in ", formatDuration(seconds));
}

/**
 * A chunk is processed: write the progress at each 10% step, with the elapsed time and the
 * estimated remaining time (the time per chunk so far); the end is written by finish()
 */
void Progress::advance()
{
    std::lock_guard<std::mutex> lock(mutex);
    done++;
    if (done >= total)
        return;
    const int step = static_cast<int>(10LL * done / total);
    if (step < nextStep)
        return;
    nextStep = step + 1;
    const double elapsed = stopwatch.seconds();
    logInfo("progress: ", static_cast<int>(100LL * done / total), "% (", done, " of ", total,
            " chunks), ", formatDuration(elapsed), " elapsed, about ",
            formatDuration(elapsed * (total - done) / done), " remaining");
}

/**
 * All the chunks are processed: write 100% and the time of the processing
 */
void Progress::finish()
{
    std::lock_guard<std::mutex> lock(mutex);
    logInfo("progress: 100% (", total, " of ", total, " chunks) in ", formatDuration(stopwatch.seconds()));
}

} // namespace
//end of file
