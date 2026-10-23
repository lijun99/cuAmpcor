/**
 * @file  Options.h
 * @brief Options of the ampcor parameters
 *
 * The values are those of the integer enums in pycuampcor.options (python).
 */

#pragma once

#include "externals.h"

namespace pycuampcor {

/// Cross-correlation algorithm
enum class Algorithm : int {
    Frequency = 0,  ///< of the amplitudes, in the frequency domain, with FFTs
    Time = 1,       ///< of the amplitudes, in the time (spatial) domain
    Coherence = 2,  ///< of the complex windows (the squared coherence), in the frequency domain (two-pass only)
};

/// Cross-correlation workflow
enum class Workflow : int {
    TwoPass = 0,  ///< a first pass without the antialiasing oversampling
    OnePass = 1,  ///< one pass with the antialiasing oversampling
};

/// Removal of the phase ramp before the antialiasing oversampling
enum class DerampMethod : int {
    Magnitude = 0,  ///< take the amplitudes (e.g., for TOPS)
    Complex = 1,    ///< remove a linear phase ramp, estimated from the average phase difference
    None = 2,       ///< no deramping
};

/// Axis (or axes) of the phase ramp to remove
enum class DerampAxis : int {
    Down = 0,    ///< down (azimuth)
    Across = 1,  ///< across (range)
    Both = 2,    ///< both
};

/// Oversampling method of the correlation surface
enum class OversamplingMethod : int {
    FFT = 0,   ///< FFT
    Sinc = 1,  ///< sinc interpolation
};

/// Pixel type of an image (the value is the number of floats in a pixel)
enum class DataType : int {
    Float32 = 1,    ///< real (amplitude) images
    Complex64 = 2,  ///< complex images
};

/// the name of an option, for the messages
inline const char *optionName(Algorithm value)
{
    switch (value) {
        case Algorithm::Frequency: return "frequency domain";
        case Algorithm::Time: return "time domain";
        case Algorithm::Coherence: return "coherence (experimental)";
    }
    return "?";
}

/// the name of an option, for the messages
inline const char *optionName(Workflow value)
{
    return value == Workflow::OnePass ? "one-pass" : "two-pass";
}

/// the name of an option, for the messages
inline const char *optionName(DerampMethod value)
{
    switch (value) {
        case DerampMethod::Magnitude: return "magnitude";
        case DerampMethod::Complex: return "complex";
        case DerampMethod::None: return "none";
    }
    return "?";
}

/// the name of an option, for the messages
inline const char *optionName(DerampAxis value)
{
    switch (value) {
        case DerampAxis::Down: return "down";
        case DerampAxis::Across: return "across";
        case DerampAxis::Both: return "both axes";
    }
    return "?";
}

/// the name of an option, for the messages
inline const char *optionName(OversamplingMethod value)
{
    return value == OversamplingMethod::Sinc ? "sinc" : "FFT";
}

/// the name of an option, for the messages
inline const char *optionName(DataType value)
{
    return value == DataType::Float32 ? "float32" : "complex64";
}

/// size of a pixel in bytes
inline std::size_t pixelSize(DataType type)
{
    return static_cast<std::size_t>(type) * sizeof(float);
}

} // namespace
//end of file
