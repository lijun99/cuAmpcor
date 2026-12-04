/**
 * @file  test_sinc.cpp
 * @brief Tests for the sinc interpolator of correlation surfaces
 */

#include "test_util.h"

#include <algorithm>

namespace pycuampcor::PYCUAMPCOR_BACKEND::test {

/// the tests of the sinc oversampler
class SincTest : public BackendTest {
protected:
    static constexpr int n = 32;       ///< input size
    static constexpr int covs = 8;     ///< oversampling factor
    static constexpr int window = 2;   ///< only +/- window*covs around the center is interpolated
    static constexpr double pi = 3.14159265358979323846;   ///< pi

    /// a slowly varying (band-limited) function
    static double f(double x, double y)
    {
        return std::cos(2*pi*0.04*x + 0.3)*std::cos(2*pi*0.05*y) + 0.2;
    }

    /// count input images of n x n, sampling f
    std::vector<real_type> input(int count)
    {
        std::vector<real_type> v(n*n*count);
        for (int k = 0; k < count; k++)
            for (int x = 0; x < n; x++)
                for (int y = 0; y < n; y++)
                    v[(k*n + x)*n + y] = f(x, y);
        return v;
    }

    /// check the interpolated values within the window centered at (center + shift*factor)
    void check(const std::vector<real_type> &out, int k, int2 shift, int factor)
    {
        const int N = n*covs;
        const int cx = N/2 + shift.x*factor, cy = N/2 + shift.y*factor;
        for (int x = 0; x < N; x++)
            for (int y = 0; y < N; y++) {
                double v = out[(k*N + x)*N + y];
                bool inside = std::abs(x - cx) <= window*covs && std::abs(y - cy) <= window*covs;
                if (inside)
                    EXPECT_NEAR(v, f(double(x)/covs, double(y)/covs), 2e-2) << x << " " << y;
                else
                    EXPECT_EQ(v, 0) << x << " " << y;
            }
    }
};

TEST_F(SincTest, ConstantCenter)
{
    auto in = makeFrom(input(1), n, n);
    auto out = make<real_type>(n*covs, n*covs);
    OverSampler<OversamplingMethod::Sinc, real_type, device> sinc(covs, stream);
    for (int2 shift : {make_int2(0, 0), make_int2(1, -2)}) {
        const int factor = covs;
        sinc.execute(in, out, shift, factor);
        check(download(out), 0, shift, factor);
    }
}

TEST_F(SincTest, VaryingCenter)
{
    const int count = 3;
    auto in = makeFrom(input(count), n, n, count);
    auto out = make<real_type>(n*covs, n*covs, count);
    std::vector<int2> shiftV = {make_int2(0, 0), make_int2(-1, 1), make_int2(2, 0)};
    auto shifts = makeFrom(shiftV, 1, count);
    OverSampler<OversamplingMethod::Sinc, real_type, device> sinc(covs, stream);
    const int factor = covs/2;
    sinc.execute(in, out, shifts, factor);
    auto r = download(out);
    for (int k = 0; k < count; k++)
        check(r, k, shiftV[k], factor);
}

TEST_F(SincTest, SmallSurfaces)
{
    // surfaces smaller than the interpolation kernel (8 pixels) and than the interpolated window
    // (+/- 2 pixels): the indices wrap around (periodically) as many times as needed, within each
    // surface; a constant surface gives the constant (the kernel is normalized)
    const int count = 3;
    for (int m : {2, 3}) {
        std::vector<real_type> v(m*m*count);
        for (int k = 0; k < count; k++)
            std::fill(v.begin() + k*m*m, v.begin() + (k + 1)*m*m, real_type(k + 1));
        auto in = makeFrom(v, m, m, count);
        auto out = make<real_type>(m*covs, m*covs, count);
        OverSampler<OversamplingMethod::Sinc, real_type, device> sinc(covs, stream);
        // the center shifted by one input pixel (to the edge of a search range of +/- 1)
        for (int2 shift : {make_int2(1, 1), make_int2(-1, 1)}) {
            sinc.execute(in, out, shift, covs);
            const auto r = download(out);
            for (int k = 0; k < count; k++)
                for (int i = 0; i < m*covs*m*covs; i++) {
                    const real_type value = r[k*m*covs*m*covs + i];
                    if (value != 0)
                        EXPECT_NEAR(value, k + 1, 1e-4) << "size " << m << ", surface " << k << ", pixel " << i;
                }
        }
    }
}

} // namespace
