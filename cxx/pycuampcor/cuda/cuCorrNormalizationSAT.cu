/**
 * @file  cuCorrNormalizationSAT.cu
 * @brief Utilities to normalize the 2D correlation surface with the sum area table
 *
 */

// my declarations
#include "cuCorrNormalizationSAT.h"
#include "float2.h"
#include "device.h"
#include "cudaError.h"

#include <cooperative_groups.h>
#if __CUDACC_VER_MAJOR__ >= 11
#include <cooperative_groups/reduce.h>
#endif

namespace pycuampcor::cuda {

// alias for cuda cooperative groups
namespace cg = cooperative_groups;

#if __CUDACC_VER_MAJOR__ >= 11
/**
 * Cuda kernel for sum value^2 (std), with cg::reduce for NVCC 11 and above
 * Compute the sum value square (std) of the reference image
 * @param[out] sum2 sum of value square
 * @param[in] images the reference images
 * @note use one thread block for each image, blockIdx.x is image index
 */
__global__ void sum_square_kernel(ArraysView<real_type> sum2, ArraysView<const real_type> images)
{
    // get block id for each image
    int imageid = blockIdx.x;
    const int n = images.arraySize();
    const real_type *image = images.array(imageid).data_handle();

    // get the thread block
    cg::thread_block cta = cg::this_thread_block();
    // get the shared memory
    extern real_type __shared__ sdata[];

    // get the current thread
    int tid = cta.thread_rank();

    // stride over grid and add the values to shared memory
    sdata[tid] = 0;

    for(int i = tid; i < n; i += cta.size() ) {
        auto value = image[i];
        sdata[tid] += value*value;
    }

    cg::sync(cta);

    // partition thread block into tiles in size 32 (warp)
    cg::thread_block_tile<32> tile32 = cg::tiled_partition<32>(cta);

    // reduce in each tile with warp
    sdata[tid] = cg::reduce(tile32, sdata[tid], cg::plus<real_type>());
    cg::sync(cta);

    // reduce all tiles with thread 0
    if(tid == 0) {
        real_type sum = 0.0;
        for (int i = 0; i < cta.size(); i += tile32.size())
            sum += sdata[i];
        // assign the value to results
        sum2[imageid] = sum;
    }
}

#else
/**
 * Cuda kernel for sum value^2 (std), with a warp-shuffle reduction for NVCC 9 & 10
 * (see the version above)
 */
__global__ void sum_square_kernel(ArraysView<real_type> sum2, ArraysView<const real_type> images)
{
    // get block id for each image
    int imageid = blockIdx.x;
    const int n = images.arraySize();
    const real_type *image = images.array(imageid).data_handle();

    // get the thread block
    cg::thread_block cta = cg::this_thread_block();
    // get the shared memory
    extern real_type __shared__ sdata[];

    // get the current thread
    unsigned int tid = cta.thread_rank();
    unsigned int blockSize = cta.size();

    // stride over grid and add the values to the shared memory
    real_type sum = 0;

    for(int i = tid; i < n; i += blockSize ) {
        auto value = image[i];
        sum += value*value;
    }
    sdata[tid] = sum;
    cg::sync(cta);

    // do reduction in shared memory in log2 steps
    if ((blockSize >= 512) && (tid < 256)) {
        sdata[tid] = sum = sum + sdata[tid + 256];
    }
    cg::sync(cta);

    if ((blockSize >= 256) && (tid < 128)) {
        sdata[tid] = sum = sum + sdata[tid + 128];
    }
    cg::sync(cta);

    if ((blockSize >= 128) && (tid < 64)) {
        sdata[tid] = sum = sum + sdata[tid + 64];
    }
    cg::sync(cta);

    // partition thread block into tiles in size 32 (warp)
    cg::thread_block_tile<32> tile32 = cg::tiled_partition<32>(cta);

    // reduce within warp
    if(tid < 32) {
        if(blockSize >=64) sum += sdata[tid + 32];
        for (int offset = tile32.size()/2; offset >0; offset /=2) {
            sum += tile32.shfl_down(sum, offset);
        }
    }

    // return results with thread 0
    if(tid == 0) {
        // assign the value to results
        sum2[imageid] = sum;
    }
}
#endif // __CUDACC_VER_MAJOR check

/**
 * Cuda kernel for 2d sum area tables (one block per image)
 * Compute the (inclusive) sum area table of the value and value^2 of a batch of 2d images.
 * @param[out] sats the sum area tables
 * @param[out] sats2 the sum area tables of value^2
 * @param[in] images search images
 */
__global__ void sat2d_kernel(ArraysView<real_type> sats, ArraysView<real_type> sats2,
    ArraysView<const real_type> images)
{
    // get block id for each image
    int imageid = blockIdx.x;
    // image height (subleading dimension) and width (leading dimension)
    const int nx = images.height(), ny = images.width();
    real_type *sat = sats.data_handle(), *sat2 = sats2.data_handle();
    const real_type *data = images.data_handle();

    // get the thread id for each row/column
    int tid =  threadIdx.x;

    // compute prefix-sum along row at first
    // the number of rows may be bigger than the number of threads, iterate
    for (int row = tid; row < nx; row += blockDim.x) {
        // running sum for value and value^2
        real_type sum = 0.0;
        real_type sum2 = 0.0;
        // starting position for this row
        int index = (imageid*nx+row)*ny;
        // iterative over column
        for (int i=0; i<ny; i++, index++) {
            real_type val = data[index];
            sum += val;
            sat[index] = sum;
            sum2 += val*val;
            sat2[index] = sum2;
        }
    }

    // wait till all rows are done
    __syncthreads();

    // compute prefix-sum along column
    for (int col = tid; col < ny; col += blockDim.x) {

        // start position of the current column
        int index = col + imageid*nx*ny;

        // assign sum with the first line value
        real_type sum = sat[index];
        real_type sum2 = sat2[index];
    	// iterative over rest lines
    	for (int i=1; i<nx; i++) {
            index += ny;
            sum += sat[index];
            sat[index] = sum;
            sum2 += sat2[index];
            sat2[index] = sum2;
        }
    }
    // all done
}

/**
 * Cuda kernel to normalize the correlation surfaces with the sum area tables of the secondary
 * windows (one thread per pixel of the correlation surfaces, blockIdx.z the image index)
 * @param referenceSum2 the sums of the squares of the reference windows (mean subtracted)
 * @param referenceNX,referenceNY the size of the reference windows
 */
__global__ void cuCorrNormalizeSAT_kernel(ArraysView<real_type> correlation,
    ArraysView<const real_type> referenceSum2, ArraysView<const real_type> secondarySat,
    ArraysView<const real_type> secondarySat2, const int referenceNX, const int referenceNY)
{
    //get the image id from block z index
    int imageid = blockIdx.z;
    const int corNX = correlation.height(), corNY = correlation.width();
    const int secondaryNY = secondarySat.width();

    // get the thread id as pixel in correlation surface
    int tx = threadIdx.x + blockDim.x*blockIdx.x;
    int ty = threadIdx.y + blockDim.y*blockIdx.y;
    // check the range
    if (tx < corNX && ty < corNY) {
        // get the reference std
        real_type refSum2 = referenceSum2[imageid];

        // compute the sum and sum square of the search image from the sum area table
        // sum
        const real_type *sat = secondarySat.array(imageid).data_handle();
        // get sat values for four corners
        real_type topleft = (tx > 0 && ty > 0) ? sat[(tx-1)*secondaryNY+(ty-1)] : 0.0;
        real_type topright = (tx > 0 ) ? sat[(tx-1)*secondaryNY+(ty+referenceNY-1)] : 0.0;
        real_type bottomleft = (ty > 0) ? sat[(tx+referenceNX-1)*secondaryNY+(ty-1)] : 0.0;
        real_type bottomright = sat[(tx+referenceNX-1)*secondaryNY+(ty+referenceNY-1)];
        // get the sum
        real_type secondarySum = bottomright + topleft - topright - bottomleft;
        // sum of value^2
        const real_type *sat2 = secondarySat2.array(imageid).data_handle();
        // get sat2 values for four corners
        topleft = (tx > 0 && ty > 0) ? sat2[(tx-1)*secondaryNY+(ty-1)] : 0.0;
        topright = (tx > 0 ) ? sat2[(tx-1)*secondaryNY+(ty+referenceNY-1)] : 0.0;
        bottomleft = (ty > 0) ? sat2[(tx+referenceNX-1)*secondaryNY+(ty-1)] : 0.0;
        bottomright = sat2[(tx+referenceNX-1)*secondaryNY+(ty+referenceNY-1)];
        real_type secondarySum2 = bottomright + topleft - topright - bottomleft;

        // normalize the correlation surface; 0 where the secondary patch is constant (its variance
        // below the floor relative to the energy of the secondary window, the last value of sat2),
        // or the reference
        const real_type variance = secondarySum2-secondarySum*secondarySum/(referenceNX*referenceNY);
        const real_type varianceFloor = VARIANCE_FLOOR*sat2[secondarySat.arraySize()-1];
        correlation(imageid, tx, ty) = (variance > varianceFloor && refSum2 > 0)
            ? correlation(imageid, tx, ty)*rsqrt(variance*refSum2) : real_type(0);
    }
}

/**
 * Normalize the correlation surfaces with the sum area tables: the sums of the squares of the
 * reference windows, the sum area tables of the secondary windows, then the normalization
 */
void cuCorrNormalizeSAT(ArraysView<real_type> correlation, ArraysView<const real_type> reference,
    ArraysView<const real_type> secondary, ArraysView<real_type> referenceSum2,
    ArraysView<real_type> secondarySat, ArraysView<real_type> secondarySat2, cudaStream_t stream)
{
    // compute the std of reference image
    // note that the mean is already subtracted
    int nthreads = 256;
    int sMemSize = nthreads*sizeof(real_type);
    int nblocks = reference.count();
    sum_square_kernel<<<nblocks, nthreads, sMemSize, stream>>>(referenceSum2, reference);
    checkCudaAsyncErrors();

    // compute the sum area table of the search images
    sat2d_kernel<<<nblocks, nthreads, 0, stream>>>(secondarySat, secondarySat2, secondary);
    checkCudaAsyncErrors();

    nthreads = NTHREADS2D;
    dim3 blockSize(nthreads, nthreads, 1);
    dim3 gridSize(divUp(correlation.height(),nthreads), divUp(correlation.width(),nthreads), correlation.count());
    cuCorrNormalizeSAT_kernel<<<gridSize, blockSize, 0, stream>>>(correlation,
        referenceSum2, secondarySat, secondarySat2, reference.height(), reference.width());
    checkCudaAsyncErrors();
}

} // namespace