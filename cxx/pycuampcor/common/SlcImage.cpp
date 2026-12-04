/**
 * @file  SlcImage.cpp
 * @brief Image sources: a raw binary file read with a memory map, and the choice of the reader
 */

#include "SlcImage.h"
#ifdef PYCUAMPCOR_WITH_HDF5
#include "Hdf5SlcImage.h"
#endif
#ifdef PYCUAMPCOR_WITH_GDAL
#include "GdalSlcImage.h"
#endif

// posix: the files and their memory maps
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace pycuampcor {

/**
 * Split an image name HDF5:<file>:<dataset> into the file and the dataset
 *
 * The file may be quoted; otherwise the dataset starts at the last ":/" (an absolute path), or
 * else after the last ':'. The dataset is returned as an absolute path.
 */
bool SlcImage::parseHdf5Name(const std::string& name, std::string& file, std::string& dataset)
{
    const std::string prefix = "HDF5:";
    if (name.compare(0, prefix.size(), prefix) != 0)
        return false;
    const std::string rest = name.substr(prefix.size());
    size_t sep;
    if (!rest.empty() && rest[0] == '"') {
        // quoted file name
        const size_t quote = rest.find('"', 1);
        if (quote == std::string::npos || quote + 1 >= rest.size() || rest[quote + 1] != ':')
            throw std::invalid_argument("Invalid HDF5 image name " + name + "; expect HDF5:\"<file>\":<dataset>");
        file = rest.substr(1, quote - 1);
        sep = quote + 1;
    }
    else {
        // the dataset is an absolute path (from the last ":/"), or else after the last ':'
        sep = rest.rfind(":/");
        if (sep == std::string::npos)
            sep = rest.rfind(':');
        if (sep == std::string::npos || sep == 0)
            throw std::invalid_argument("Invalid HDF5 image name " + name + "; expect HDF5:<file>:<dataset>");
        file = rest.substr(0, sep);
    }
    dataset = rest.substr(sep + 1);
    // as an absolute path with a single leading '/'
    const size_t first = dataset.find_first_not_of('/');
    if (first == std::string::npos)
        throw std::invalid_argument("Invalid HDF5 image name " + name + "; no dataset is given");
    dataset = "/" + dataset.substr(first);
    return true;
}

/**
 * Whether HDF5 datasets are supported (built with HDF5)
 */
bool SlcImage::hasHdf5()
{
#ifdef PYCUAMPCOR_WITH_HDF5
    return true;
#else
    return false;
#endif
}

/**
 * Whether rasters are read with GDAL (built with GDAL)
 */
bool SlcImage::hasGdal()
{
#ifdef PYCUAMPCOR_WITH_GDAL
    return true;
#else
    return false;
#endif
}

/**
 * Whether the image name is of a GDAL raster for the auto reader: it ends with .tif, .tiff or
 * .vrt, in any case
 */
bool SlcImage::isGdalName(const std::string& name)
{
    const size_t dot = name.rfind('.');
    if (dot == std::string::npos)
        return false;
    std::string ext = name.substr(dot + 1);
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
    return ext == "tif" || ext == "tiff" || ext == "vrt";
}

/**
 * The size and the pixel type of an image, read from it, with the reader chosen as by open
 */
ImageInfo SlcImage::info(const std::string& filepath, const std::string& reader)
{
    if (reader != "auto" && reader != "raw" && reader != "hdf5" && reader != "gdal")
        throw std::invalid_argument("Unknown image reader " + reader + " for " + filepath
            + "; expect auto, raw, hdf5 or gdal");
    ImageInfo result;
    std::string file, dataset;
    if (reader == "hdf5" || (reader == "auto" && parseHdf5Name(filepath, file, dataset))) {
        if (reader == "hdf5" && !parseHdf5Name(filepath, file, dataset))
            parseHdf5Name("HDF5:" + filepath, file, dataset);
#ifdef PYCUAMPCOR_WITH_HDF5
        result = Hdf5SlcImage::info(file, dataset);
        if (result.pixelSize == 0)
            throw std::runtime_error("The HDF5 dataset " + dataset + " in " + file
                + " is neither float32 nor complex64 (a compound of two float32)");
        return result;
#else
        throw std::runtime_error("Cannot read " + filepath + ": pycuampcor is built without HDF5 support");
#endif
    }
    if (reader == "gdal" || (reader == "auto" && isGdalName(filepath))) {
#ifdef PYCUAMPCOR_WITH_GDAL
        return GdalSlcImage::info(filepath);
#else
        throw std::runtime_error("Cannot read " + filepath + ": pycuampcor is built without GDAL support");
#endif
    }
    // a raw file: its GDAL metadata (its .vrt, or the file itself, e.g., with an ENVI .hdr)
#ifdef PYCUAMPCOR_WITH_GDAL
    const std::string vrt = filepath + ".vrt";
    const std::string meta = (::access(vrt.c_str(), R_OK) == 0) ? vrt : filepath;
    try {
        result = GdalSlcImage::info(meta, true);
    }
    catch (const std::runtime_error& e) {
        throw std::runtime_error("No size for the raw image " + filepath + ": give its size, or "
            "describe it with a .vrt or an ENVI .hdr (" + e.what() + ")");
    }
    if (result.pixelSize == 0)
        throw std::runtime_error("The raw image " + filepath + " (described by " + meta
            + ") is neither Float32 nor CFloat32; give the size and type, or read it with GDAL");
    return result;
#else
    throw std::runtime_error("No size for the raw image " + filepath
        + ": give its size (pycuampcor is built without GDAL to read its metadata)");
#endif
}

/**
 * Open an image with the given reader: an HDF5 dataset (Hdf5SlcImage), a GDAL raster
 * (GdalSlcImage) or a raw binary file (MmapSlcImage)
 */
std::unique_ptr<SlcImage> SlcImage::open(const std::string& filepath, const std::string& reader,
                                         size_t img_height, size_t img_width,
                                         size_t pixel_size, size_t buffer_size)
{
    if (reader != "auto" && reader != "raw" && reader != "hdf5" && reader != "gdal")
        throw std::invalid_argument("Unknown image reader " + reader + " for " + filepath
            + "; expect auto, raw, hdf5 or gdal");
    std::string file, dataset;
    if (reader == "hdf5" || (reader == "auto" && parseHdf5Name(filepath, file, dataset))) {
        // the HDF5: prefix is optional with the hdf5 reader
        if (reader == "hdf5" && !parseHdf5Name(filepath, file, dataset))
            parseHdf5Name("HDF5:" + filepath, file, dataset);
#ifdef PYCUAMPCOR_WITH_HDF5
        return std::make_unique<Hdf5SlcImage>(file, dataset, img_height, img_width, pixel_size, buffer_size);
#else
        throw std::runtime_error("Cannot read " + filepath + ": pycuampcor is built without HDF5 support");
#endif
    }
    if (reader == "gdal" || (reader == "auto" && isGdalName(filepath))) {
#ifdef PYCUAMPCOR_WITH_GDAL
        return std::make_unique<GdalSlcImage>(filepath, img_height, img_width, pixel_size);
#else
        throw std::runtime_error("Cannot read " + filepath + ": pycuampcor is built without GDAL support");
#endif
    }
    return std::make_unique<MmapSlcImage>(filepath, img_height, img_width, pixel_size, buffer_size);
}

/**
 * Open a raw binary file, checking that it is large enough for the image size
 *
 * The file is mapped on demand, by the first tile loaded.
 */
MmapSlcImage::MmapSlcImage(const std::string& filepath, size_t img_height, size_t img_width, size_t pixel_size, size_t buffer_size)
    : width(img_width), height(img_height), pixel_size(pixel_size), fd(-1), mapped_data(nullptr),
      mapped_offset(0), mapped_size(0)
{
    file_size = width * height * pixel_size;
    max_map_size = buffer_size*1024*1024*1024;
    page_size = sysconf(_SC_PAGE_SIZE);  // Get system page size

    // Open the file
    fd = ::open(filepath.c_str(), O_RDONLY);
    if (fd == -1) {
        throw std::runtime_error("Failed to open file: " + filepath);
    }
    // check the file is large enough for the given image size
    struct stat st;
    if (fstat(fd, &st) == 0 && static_cast<size_t>(st.st_size) < file_size) {
        close(fd);
        fd = -1;
        throw std::runtime_error("The file " + filepath + " (" + std::to_string(st.st_size)
            + " bytes) is smaller than the image size " + std::to_string(height) + " x "
            + std::to_string(width) + " x " + std::to_string(pixel_size) + " bytes");
    }
}

/**
 * Remap the window if the byte range [required_start, required_end) of the file is not in it
 *
 * The new window starts at the page containing required_start, and has the buffer size (enlarged
 * if needed for the range), or up to the end of the file.
 */
void MmapSlcImage::remapIfNeeded(size_t required_start, size_t required_end)
{

    if(required_start < mapped_offset || required_end > mapped_offset + mapped_size)
    {
        // out of range, remap
        // unmap first, if necessary
        if(mapped_data!=nullptr)
            munmap(mapped_data, mapped_size);
        // align new mapping offset
        // round to the page size
        mapped_offset = (required_start/page_size)*page_size;
        // the requested range must be within the file
        if (required_end > file_size) {
            mapped_data = nullptr;
            mapped_size = 0;
            throw std::runtime_error("The requested image tile exceeds the file size; check the image size");
        }
        // the buffer size, enlarged if a tile needs more (e.g., chunks of many lines with a large skip);
        // the mapping only reserves address space, pages are read on demand
        max_map_size = std::max(max_map_size, required_end - mapped_offset);
        // compute the mapped size, not to exceed the buffer size
        mapped_size = std::min(file_size - mapped_offset, max_map_size);
        // remap
        mapped_data = mmap(nullptr, mapped_size, PROT_READ, MAP_PRIVATE, fd, mapped_offset);
        if (mapped_data == MAP_FAILED) {
            mapped_data = nullptr;
            mapped_size = 0;
            throw std::runtime_error("Failed to mmap file at offset " + std::to_string(mapped_offset));
        }
    }
    // else - in range, do nothing
}

/**
 * Load a tile of h_tile x w_tile pixels from the mapped file to host memory
 * @param host the tile in host memory, row major with a pitch of w_tile pixels
 * @param h_offset Down/Height offset
 * @param w_offset Across/Width offset
 * @param h_tile Down/Height tile size
 * @param w_tile Across/Width tile size
 */
void MmapSlcImage::loadToHost(void *host, size_t h_offset, size_t w_offset, size_t h_tile, size_t w_tile)
{
    size_t tileStartAddress = (h_offset*width + w_offset)*pixel_size;
    size_t tileLastAddress = ((h_offset+h_tile-1)*width + w_offset + w_tile)*pixel_size;

    // remapping changes the shared mapped region; serialize among workers
    std::lock_guard<std::mutex> lock(mutex);

    remapIfNeeded(tileStartAddress, tileLastAddress);

    char *startPtr = static_cast<char *>(mapped_data);
    startPtr += tileStartAddress - mapped_offset;

    // @note
    // We assume down/across directions as rows/cols. Therefore, SLC mmap and host tile both use row major.
    for (size_t i = 0; i < h_tile; i++)
        std::memcpy(static_cast<char *>(host) + i*w_tile*pixel_size, startPtr + i*width*pixel_size, w_tile*pixel_size);
}

/**
 * Unmap the window and close the file
 */
MmapSlcImage::~MmapSlcImage()
{
    if (mapped_data!=nullptr) {
        munmap(mapped_data, mapped_size);
    }
    if (fd != -1) {
        close(fd);
    }
}
  	  
// end of file

} // namespace