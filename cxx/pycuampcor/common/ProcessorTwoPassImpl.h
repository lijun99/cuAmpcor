/**
 * @file  ProcessorTwoPassImpl.h
 * @brief The two-pass workflow: the implementation
 *
 * The definitions of the member functions of ProcessorTwoPass (templates); only the packages'
 * processors.cpp include them (see ProcessorImpl.h).
 */

#pragma once

#include "ProcessorTwoPass.h"
#include "Options.h"
#include "Parameter.h"
#include "Correlator.h"
#include "Normalizer.h"
#include "logging.h"

namespace pycuampcor {

/**
 * Process the chunk (idxDown, idxAcross), and write its results to the output images
 * @param idxDown,idxAcross the index of the chunk, down and across
 * @param chunk the chunk, loaded by the chunk loader
 */
template <template <typename> class arrayT>
void ProcessorTwoPass<arrayT>::run(int idxDown, int idxAcross, const chunk_type &chunk)
{
    using traits = typename base_type::traits;
    setIndex(idxDown, idxAcross);

    // ==== first pass, at the raw pixel spacing ====

    // the reference and secondary windows
    copyToBatch(chunk.reference, param.referenceStartPixelDown, param.referenceStartPixelAcross,
        c_referenceBatchRaw);
    copyToBatch(chunk.secondary, param.secondaryStartPixelDown, param.secondaryStartPixelAcross,
        c_secondaryBatchRaw);
    // dump: write the intermediate arrays to files, in debug builds only (CUAMPCOR_DEBUG, defined
    // without NDEBUG); a no-op otherwise
    dump(c_referenceBatchRaw, "c_referenceBatchRaw");
    dump(c_secondaryBatchRaw, "c_secondaryBatchRaw");

    if (coherent()) {
        // the coherence surfaces of the complex windows, e.g., 41 x 41 for a half search range of 20
        coherenceRaw->execute(c_referenceBatchRaw, c_secondaryBatchRaw, r_corrBatchRaw);
        dump(r_corrBatchRaw, "r_corrBatchRaw");
    }
    else {
        // the amplitudes of the windows, with the mean of the reference windows subtracted
        cuArraysAbs(c_referenceBatchRaw, r_referenceBatchRaw, stream);
        dump(r_referenceBatchRaw, "r_referenceBatchRaw");
        cuArraysSubtractMean(r_referenceBatchRaw, stream);
        dump(r_referenceBatchRaw, "r_referenceBatchRawSubMean");
        cuArraysAbs(c_secondaryBatchRaw, r_secondaryBatchRaw, stream);
        dump(r_secondaryBatchRaw, "r_secondaryBatchRaw");

        // the normalized correlation surfaces, e.g., 41 x 41 for a half search range of 20
        correlate(r_referenceBatchRaw, r_secondaryBatchRaw, r_corrBatchRaw,
            correlatorRaw.get(), corrNormalizerRaw.get(), "r_corrBatchRaw");
    }

    // the peaks, to the pixel
    cuArraysMaxloc2D(r_corrBatchRaw, offsetInit, r_maxval, stream);
    // the covariance of the offsets
    cuEstimateVariance(r_corrBatchRaw, offsetInit, r_maxval,
        param.windowSizeHeightRaw*param.windowSizeWidthRaw, 1, r_covValue, stream);
    // the SNR: the peak over the mean of the correlation surface around it
    cuArraysCopyExtractCorr(r_corrBatchRaw, r_corrBatchRawZoomIn, i_corrBatchZoomInValid,
        offsetInit, stream);
    cuArraysSumCorr(r_corrBatchRawZoomIn, i_corrBatchZoomInValid, r_corrBatchSum,
        i_corrBatchValidCount, stream);
    dump(r_maxval, "r_maxval");
    dump(r_corrBatchRawZoomIn, "r_corrBatchRawStatZoomIn");
    dump(i_corrBatchZoomInValid, "i_corrBatchZoomInValid");
    dump(r_corrBatchSum, "r_corrBatchSum");
    dump(i_corrBatchValidCount, "i_corrBatchValidCount");
    cuEstimateSnr(r_corrBatchSum, i_corrBatchValidCount, r_maxval, r_snrValue, stream);
    dump(offsetInit, "i_offsetInit");
    dump(r_snrValue, "r_snrValue");
    dump(r_covValue, "r_covValue");

    // ==== second pass, oversampled, around the first peak ====

    // the starting pixels of the secondary windows around the peaks, with a half search range of
    // halfZoomWindowSizeRaw (e.g., 4 pixels) instead of halfSearchRange*Raw; the first pixel of
    // the zoom-in surfaces kept in the surfaces of even size, and the shifts of the peaks from their
    // centers (in the oversampled pixels of the surfaces)
    cuDetermineSecondaryExtractOffset(offsetInit, zoomInStart, maxLocShift,
        param.halfSearchRangeDownRaw, param.halfSearchRangeAcrossRaw,   // old range
        param.halfZoomWindowSizeRaw, param.halfZoomWindowSizeRaw,       // new range
        param.rawDataOversamplingFactor, stream);
    dump(offsetInit, "i_offsetInitAdjusted");
    dump(zoomInStart, "i_zoomInStart");
    dump(maxLocShift, "i_maxLocShift");

    if (coherent()) {
        // the secondary windows around the peaks; both windows deramped with the ramp of the
        // reference window (keeping their relative phase), and oversampled
        cuArraysCopyExtract(c_secondaryBatchRaw, c_secondaryBatchZoomIn, offsetInit, stream);
        dump(c_secondaryBatchZoomIn, "c_secondaryBatchZoomInRaw");
        cuDerampByReference(param.derampMethod, c_referenceBatchRaw, c_secondaryBatchZoomIn,
            param.derampAxis, stream);
        dump(c_referenceBatchRaw, "c_referenceBatchRawDeramped");
        dump(c_secondaryBatchZoomIn, "c_secondaryBatchZoomInDeramped");
        referenceBatchOverSampler.execute(c_referenceBatchRaw, c_referenceBatchOverSampled);
        secondaryBatchOverSampler.execute(c_secondaryBatchZoomIn, c_secondaryBatchOverSampled);
        dump(c_referenceBatchOverSampled, "c_referenceBatchOverSampled");
        dump(c_secondaryBatchOverSampled, "c_secondaryBatchOverSampled");

        // the coherence surfaces of the oversampled windows
        coherenceOverSampled->execute(c_referenceBatchOverSampled, c_secondaryBatchOverSampled,
            r_corrBatchZoomIn);
        dump(r_corrBatchZoomIn, "r_corrBatchZoomIn");
    }
    else {
        // the reference windows: deramped, oversampled, their amplitudes with the mean subtracted
        cuDeramp(param.derampMethod, c_referenceBatchRaw, param.derampAxis, stream);
        dump(c_referenceBatchRaw, "c_referenceBatchRawDeramped");
        referenceBatchOverSampler.execute(c_referenceBatchRaw, c_referenceBatchOverSampled);
        cuArraysAbs(c_referenceBatchOverSampled, r_referenceBatchOverSampled, stream);
        dump(c_referenceBatchOverSampled, "c_referenceBatchOverSampled");
        dump(r_referenceBatchOverSampled, "r_referenceBatchOverSampled");
        cuArraysSubtractMean(r_referenceBatchOverSampled, stream);
        dump(r_referenceBatchOverSampled, "r_referenceBatchOverSampledSubMean");

        // the secondary windows around the peaks: deramped, oversampled, their amplitudes
        cuArraysCopyExtract(c_secondaryBatchRaw, c_secondaryBatchZoomIn, offsetInit, stream);
        dump(c_secondaryBatchZoomIn, "c_secondaryBatchZoomInRaw");
        cuDeramp(param.derampMethod, c_secondaryBatchZoomIn, param.derampAxis, stream);
        dump(c_secondaryBatchZoomIn, "c_secondaryBatchZoomInDeramped");
        secondaryBatchOverSampler.execute(c_secondaryBatchZoomIn, c_secondaryBatchOverSampled);
        cuArraysAbs(c_secondaryBatchOverSampled, r_secondaryBatchOverSampled, stream);
        dump(c_secondaryBatchOverSampled, "c_secondaryBatchOverSampled");
        dump(r_secondaryBatchOverSampled, "r_secondaryBatchOverSampled");

        // the normalized correlation surfaces of the oversampled windows
        correlate(r_referenceBatchOverSampled, r_secondaryBatchOverSampled, r_corrBatchZoomIn,
            correlatorOverSampled.get(), corrNormalizerOverSampled.get(), "r_corrBatchZoomIn");
    }

    // of even size, without the last row and column, or the first ones if the peak is shifted
    // toward the end (keeping a peak at the end of the search range), oversampled again around
    // the peak
    cuArraysCopyExtract(r_corrBatchZoomIn, r_corrBatchZoomInAdjust, zoomInStart, stream);
    dump(r_corrBatchZoomInAdjust, "r_corrBatchZoomInAdjust");
    oversampleSurface(r_corrBatchZoomInAdjust, r_corrBatchZoomInOverSampled, maxLocShift);

    // the peaks of the oversampled surfaces
    cuArraysMaxloc2D(r_corrBatchZoomInOverSampled, offsetZoomIn, corrMaxValue, stream);
    dump(offsetZoomIn, "i_offsetZoomIn");
    dump(corrMaxValue, "r_maxvalZoomInOversampled");

    // the offsets: the pixel peak (relative to the half search range) plus the sub-pixel peak,
    // (Init - HalfSearchRange) + (ZoomIn + ZoomInStart*covs)/(covs*ovs)
    cuSubPixelOffset2Pass(offsetInit, offsetZoomIn, zoomInStart, offsetFinal,
        param.corrSurfaceOverSamplingFactor, param.rawDataOversamplingFactor,
        param.halfSearchRangeDownRaw, param.halfSearchRangeAcrossRaw, stream);

    writeResults();
}

/**
 * A processor writing to the output images: allocate its buffers and workers
 */
template <template <typename> class arrayT>
ProcessorTwoPass<arrayT>::ProcessorTwoPass(const Parameter &param_,
    array_type<real2_type> &offsetImage, array_type<real_type> &snrImage,
    array_type<real3_type> &covImage, array_type<real_type> &peakValueImage, stream_type stream_)
    : base_type(param_, offsetImage, snrImage, covImage, peakValueImage, stream_),
      // the reference windows, from the raw size to the oversampled size
      referenceBatchOverSampler(param_.windowSizeHeightRaw, param_.windowSizeWidthRaw,
          param_.windowSizeHeight, param_.windowSizeWidth,
          param_.windowsDownInChunk*param_.windowsAcrossInChunk, stream_),
      // the secondary windows around the first peak, from the raw size to the oversampled size
      secondaryBatchOverSampler(param_.searchWindowSizeHeightRawZoomIn, param_.searchWindowSizeWidthRawZoomIn,
          param_.searchWindowSizeHeight, param_.searchWindowSizeWidth,
          param_.windowsDownInChunk*param_.windowsAcrossInChunk, stream_)
{
    using traits = typename base_type::traits;
    // the number of windows in a chunk
    const int count = param.windowsDownInChunk*param.windowsAcrossInChunk;

    // first pass (the amplitudes of the windows only if they are correlated)
    allocateArrays(c_referenceBatchRaw, param.windowSizeHeightRaw, param.windowSizeWidthRaw);
    allocateArrays(c_secondaryBatchRaw, param.searchWindowSizeHeightRaw, param.searchWindowSizeWidthRaw);
    if (!coherent()) {
        allocateArrays(r_referenceBatchRaw, param.windowSizeHeightRaw, param.windowSizeWidthRaw);
        allocateArrays(r_secondaryBatchRaw, param.searchWindowSizeHeightRaw, param.searchWindowSizeWidthRaw);
    }
    allocateArrays(r_corrBatchRaw, param.searchWindowSizeHeightRaw - param.windowSizeHeightRaw + 1,
        param.searchWindowSizeWidthRaw - param.windowSizeWidthRaw + 1);

    // second pass
    allocateArrays(c_secondaryBatchZoomIn, param.searchWindowSizeHeightRawZoomIn, param.searchWindowSizeWidthRawZoomIn);
    allocateValues(zoomInStart);
    allocateValues(maxLocShift);
    allocateArrays(c_referenceBatchOverSampled, param.windowSizeHeight, param.windowSizeWidth);
    allocateArrays(c_secondaryBatchOverSampled, param.searchWindowSizeHeight, param.searchWindowSizeWidth);
    if (!coherent()) {
        allocateArrays(r_referenceBatchOverSampled, param.windowSizeHeight, param.windowSizeWidth);
        allocateArrays(r_secondaryBatchOverSampled, param.searchWindowSizeHeight, param.searchWindowSizeWidth);
    }
    allocateArrays(r_corrBatchZoomIn, param.searchWindowSizeHeight - param.windowSizeHeight + 1,
        param.searchWindowSizeWidth - param.windowSizeWidth + 1);
    allocateArrays(r_corrBatchZoomInAdjust, param.searchWindowSizeHeight - param.windowSizeHeight,
        param.searchWindowSizeWidth - param.windowSizeWidth);
    allocateArrays(r_corrBatchZoomInOverSampled, param.corrZoomWindowSize * param.corrSurfaceOverSamplingFactor,
        param.corrZoomWindowSize * param.corrSurfaceOverSamplingFactor);
    createSurfaceOversampler(param.corrZoomWindowSize, param.corrZoomWindowSize);

    // the cross-correlators of both passes: of the complex windows (the coherence), or of their
    // amplitudes (by the algorithm) with the normalizers
    if (coherent()) {
        coherenceRaw = std::make_unique<coherence_correlator_type>(param.searchWindowSizeHeightRaw,
            param.searchWindowSizeWidthRaw, count, stream);
        coherenceOverSampled = std::make_unique<coherence_correlator_type>(param.searchWindowSizeHeight,
            param.searchWindowSizeWidth, count, stream);
    }
    else {
        correlatorRaw = newWindowCorrelator<arrayT>(param.algorithm,
            param.searchWindowSizeHeightRaw, param.searchWindowSizeWidthRaw, count, stream);
        correlatorOverSampled = newWindowCorrelator<arrayT>(param.algorithm,
            param.searchWindowSizeHeight, param.searchWindowSizeWidth, count, stream);
        corrNormalizerRaw = traits::newNormalizer(param.searchWindowSizeHeightRaw,
            param.searchWindowSizeWidthRaw, count);
        corrNormalizerOverSampled = traits::newNormalizer(param.searchWindowSizeHeight,
            param.searchWindowSizeWidth, count);
    }

    logDebug("all objects in chunk are created");
}

/**
 * Release the buffers and workers (they are released with their owners)
 */
template <template <typename> class arrayT>
ProcessorTwoPass<arrayT>::~ProcessorTwoPass() = default;

} // namespace
//end of file
