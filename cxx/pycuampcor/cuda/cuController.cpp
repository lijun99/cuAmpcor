/**
 * @file  cuController.cpp
 * @brief The controller running ampcor on a CUDA device
 */

#include "cuController.h"
#include "cuChunkLoader.h"
#include "Layers.h"
#include "api.h"
#include "traits.h"
#include "Processor.h"
#include "cuArrays.h"
#include "ArraysFile.h"
#include "cuArraysCopy.h"
#include "cudaError.h"
#include "device.h"
#include "float2.h"
#include "logging.h"
#include "RunLog.h"
#include "SlcImage.h"

namespace pycuampcor::cuda {

namespace {

/// the output images of a layer; the run images, written by the processors, are padded to
/// whole chunks, and extracted to the output images at the end
struct LayerImages {
    cuArrays<real2_type> offsetRun, offset;        ///< the dense offsets
    cuArrays<real_type> snrRun, snr;               ///< the SNR
    cuArrays<real3_type> covRun, cov;              ///< the covariance
    cuArrays<real_type> peakValueRun, peakValue;   ///< the correlation peak

    /// allocate the run and output images of a layer; the run images cover whole chunks: they may
    /// be larger than the output images
    explicit LayerImages(const Parameter &param)
        : offsetRun(runHeight(param), runWidth(param)), offset(param.numberWindowDown, param.numberWindowAcross),
          snrRun(runHeight(param), runWidth(param)), snr(param.numberWindowDown, param.numberWindowAcross),
          covRun(runHeight(param), runWidth(param)), cov(param.numberWindowDown, param.numberWindowAcross),
          peakValueRun(runHeight(param), runWidth(param)), peakValue(param.numberWindowDown, param.numberWindowAcross)
    {}

    /// the height of the run images: the windows down in whole chunks
    static int runHeight(const Parameter &param)
    {
        return param.numberChunkDown * param.windowsDownInChunk;
    }
    /// the width of the run images: the windows across in whole chunks
    static int runWidth(const Parameter &param)
    {
        return param.numberChunkAcross * param.windowsAcrossInChunk;
    }

    /// extract the run images to the output images, and write them (and the gross offsets) to files
    void write(const Parameter &param, cudaStream_t stream)
    {
        cuArraysCopyExtract(offsetRun, offset, make_int2(0,0), stream);
        cuArraysCopyExtract(snrRun, snr, make_int2(0,0), stream);
        cuArraysCopyExtract(covRun, cov, make_int2(0,0), stream);
        cuArraysCopyExtract(peakValueRun, peakValue, make_int2(0,0), stream);

        // the dense offsets, to the host
        std::vector<real2_type> offsetHost = offset.toHost(stream);
        // the gross offsets of the windows
        std::vector<real2_type> grossOffset(offsetHost.size());
        for(int i=0; i< param.numberWindows; i++)
            grossOffset[i] = make_real2(param.grossOffsetDown[i], param.grossOffsetAcross[i]);
        // the dense offsets, with the gross offsets added if they are merged
        if (param.mergeGrossOffset) {
            for(int i=0; i< param.numberWindows; i++)
                offsetHost[i] += grossOffset[i];
        }
        writeArraysToFile(param.offsetImageName, ArraysView<const real2_type>(offsetHost.data(),
            offset.height(), offset.width()));
        writeArraysToFile(param.grossOffsetImageName, ArraysView<const real2_type>(grossOffset.data(),
            offset.height(), offset.width()));

        // the statistics
        snr.outputToFile(param.snrImageName, stream);
        cov.outputToFile(param.covImageName, stream);
        peakValue.outputToFile(param.peakValueImageName, stream);
    }
};

/// a worker: a CUDA stream, with its chunk loader and the processors of the layers
struct Worker {
    cudaStream_t stream;                                          ///< the stream of the worker
    std::unique_ptr<ChunkLoader> loader;                          ///< loads the chunks
    std::vector<std::unique_ptr<processor_t>> processors;   ///< one per layer

    /// a worker with a new stream
    Worker() { checkCudaErrors(cudaStreamCreate(&stream)); }
    Worker(const Worker&) = delete;
    Worker& operator=(const Worker&) = delete;
    /// release the processors and the loader (their fft plans and copies use the stream), then the stream
    ~Worker()
    {
        processors.clear();
        loader.reset();
        checkCudaErrors(cudaStreamDestroy(stream));
    }
};

} // namespace

/**
 * The default number of windows in a chunk on the device
 */
void defaultWindowsInChunk(const Parameter &param, int &down, int &across)
{
    // windows in a chunk are processed in parallel; 2x the number of SMs keeps the GPU busy
    // (benchmarked on V100 and RTX PRO 6000 Blackwell), stacked down (SM/4) to share more rows
    const int sms = getSMCount(param.deviceID);
    down = std::max(sms / 4, 1);
    across = 8;
}

/**
 * Set up the parameters with the default number of windows in a chunk on the device
 */
void setupParameters(Parameter &param)
{
    // the default is needed (and, for CUDA, the device queried) only if a number is automatic (0)
    int down = 0, across = 0;
    if (param.numberWindowDownInChunk <= 0 || param.numberWindowAcrossInChunk <= 0)
        defaultWindowsInChunk(param, down, across);
    param.setupParameters(down, across);
}

/**
 * Whether the computations and the outputs are in double precision
 */
bool Controller::isDoublePrecision()
{
#ifdef CUAMPCOR_DOUBLE
    return true;
#else
    return false;
#endif
}

/**
 * Run ampcor with the parameters, and write the outputs
 */
void Controller::runAmpcor()
{
    runAmpcorLayers({this});
}

/**
 * Run several layers (parameter sets) sharing the images and the chunk partition
 * Each chunk is loaded once and processed by all layers. The device (deviceID) and the number
 * of streams (nStreams) are taken from the first layer.
 */
void Controller::runAmpcorLayers(const std::vector<Controller *> &layers)
{
    std::vector<Parameter *> params;
    for (auto *layer : layers)
        params.push_back(layer->param.get());
    // check whether the parameters are set up and compatible, and get the chunks to load
    const auto footprints = chunkFootprints({params.begin(), params.end()});
    const Parameter &param = *params.front();
    const int nLayers = params.size();

    // select the device for this thread; all layers run on it
    const Stopwatch stopwatch;
    const int deviceID = gpuDeviceInit(param.deviceID);
    for (auto *p : params)
        p->deviceID = deviceID;
    cudaDeviceProp prop;
    checkCudaErrors(cudaGetDeviceProperties(&prop, deviceID));
    logInfo("pycuampcor ", version(), ": CUDA implementation, ",
            precisionName(layers.front()->isDoublePrecision()));
    logInfo("  GPU ", deviceID, ": ", prop.name, " (", prop.multiProcessorCount,
            " SMs, compute capability ", prop.major, ".", prop.minor, "), ", param.nStreams,
            " CUDA stream", param.nStreams > 1 ? "s" : "");

    // the reference and secondary images, with the largest buffer of the layers
    int mmapSizeInGB = 0;
    for (const auto *p : params)
        mmapSizeInGB = std::max(mmapSizeInGB, p->mmapSizeInGB);
    logDebug("Opening reference image ", param.referenceImageName, "...");
    auto referenceImage = SlcImage::open(param.referenceImageName, param.referenceImageReader,
        param.referenceImageHeight, param.referenceImageWidth,
        pixelSize(param.referenceImageDataType), mmapSizeInGB);
    logDebug("Opening secondary image ", param.secondaryImageName, "...");
    auto secondaryImage = SlcImage::open(param.secondaryImageName, param.secondaryImageReader,
        param.secondaryImageHeight, param.secondaryImageWidth,
        pixelSize(param.secondaryImageDataType), mmapSizeInGB);

    // the output images of each layer
    std::vector<std::unique_ptr<LayerImages>> images;
    for (const auto *p : params)
        images.push_back(std::make_unique<LayerImages>(*p));

    // the workers, one per stream, each with its loader and the processors of the layers
    const int nWorkers = param.nStreams;
    std::vector<std::unique_ptr<Worker>> workers(nWorkers);
    for (auto &worker : workers) {
        worker = std::make_unique<Worker>();
        worker->loader = std::make_unique<ChunkLoader>(
            footprints.first, param.referenceImageDataType, *referenceImage,
            footprints.second, param.secondaryImageDataType, *secondaryImage,
            worker->stream);
        for (int l = 0; l < nLayers; l++) {
            LayerImages &im = *images[l];
            worker->processors.push_back(processor_t::create(params[l]->workflow, *params[l],
                im.offsetRun, im.snrRun, im.covRun, im.peakValueRun, worker->stream));
        }
    }

    const int nChunksDown = param.numberChunkDown;
    const int nChunksAcross = param.numberChunkAcross;
    const int nChunks = nChunksDown*nChunksAcross;
    logRunSettings(params, *referenceImage, *secondaryImage);
    Progress progress(nChunks);

    // assign the chunks to the streams in turn; the work of each chunk is queued on its stream
    const int message_interval = std::max(nChunksDown/10, 1);
    for (int k = 0; k < nChunks; k++) {
        const int i = k / nChunksAcross;
        const int j = k % nChunksAcross;
        if (j == 0 && i%message_interval == 0)
            logDebug("Processing chunks (", i+1, ", x) - (", std::min(nChunksDown, i+message_interval),
                ", x) out of ", nChunksDown);
        auto &worker = *workers[k % nWorkers];
        // load the chunk once, and process it for all layers
        const Chunk &chunk = worker.loader->load(k);
        for (auto &processor : worker.processors)
            processor->run(i, j, chunk);
        // queued: a stream waits for its earlier copies before reusing its buffers, so the chunks
        // queued are at most a few (about two per stream) ahead of the chunks processed
        progress.advance();
    }

    // wait for all streams to finish
    checkCudaErrors(cudaDeviceSynchronize());
    progress.finish();

    // write the outputs of each layer
    for (int l = 0; l < nLayers; l++)
        images[l]->write(*params[l], workers[0]->stream);
    logRunOutputs(params, layers.front()->isDoublePrecision(), stopwatch.seconds());
}

} // namespace
//end of file
