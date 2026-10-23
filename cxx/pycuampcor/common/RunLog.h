/**
 * @file  RunLog.h
 * @brief The messages of a run: the settings, the progress with the estimated remaining time,
 *        and the outputs
 */

#pragma once

#include "Parameter.h"
#include "SlcImage.h"

#include <chrono>
#include <mutex>
#include <string>
#include <vector>

namespace pycuampcor {

/// the version of pycuampcor
const char *version();

/// a duration in seconds as text, e.g., "0.21 s", "31 s", "4 min 39 s", "1 h 02 min"
std::string formatDuration(double seconds);

/// the precision of the computations and the outputs, as text
inline const char *precisionName(bool doublePrecision)
{
    return doublePrecision ? "double precision (float64)" : "single precision (float32)";
}

/// write the settings of a run: the images, the windows and options of each layer, the chunks
void logRunSettings(const std::vector<Parameter *> &params,
                    const SlcImage &reference, const SlcImage &secondary);

/// write the outputs of each layer and the time of the run
void logRunOutputs(const std::vector<Parameter *> &params, bool doublePrecision, double seconds);

/// the time elapsed since its creation
class Stopwatch {
public:
    /// the seconds elapsed since the creation
    double seconds() const
    {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }

private:
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();  ///< the creation time
};

/// the progress of the chunks processed: written at about every 10%, with the elapsed time and
/// the estimated remaining time, and at the end with the time of the processing
class Progress {
public:
    /// the progress of total chunks
    explicit Progress(int total) : total(total) {}

    /// a chunk is processed (thread-safe); write the progress at each 10% step, except at the end
    void advance();

    /// all the chunks are processed: write 100% and the time of the processing
    void finish();

private:
    int total;           ///< the number of chunks
    int done = 0;        ///< the number of chunks processed
    int nextStep = 1;    ///< the next 10% step to write
    Stopwatch stopwatch; ///< the time since the start of the processing
    std::mutex mutex;    ///< serialize the updates among the workers
};

} // namespace
//end of file
