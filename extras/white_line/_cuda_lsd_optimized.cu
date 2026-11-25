/*
 * STD path adapted from OpenCV 5.0.0 modules/imgproc/src/lsd.cpp.
 * Copyright (C) 2013, OpenCV Foundation, all rights reserved.
 * Third party copyrights are property of their respective owners.
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 *   * Redistributions of source code must retain the above copyright notice,
 *     this list of conditions and the following disclaimer.
 *
 *   * Redistributions in binary form must reproduce the above copyright notice,
 *     this list of conditions and the following disclaimer in the documentation
 *     and/or other materials provided with the distribution.
 *
 *   * The name of the copyright holders may not be used to endorse or promote products
 *     derived from this software without specific prior written permission.
 *
 * This software is provided by the copyright holders and contributors "as is" and
 * any express or implied warranties, including, but not limited to, the implied
 * warranties of merchantability and fitness for a particular purpose are disclaimed.
 * In no event shall the Intel Corporation or contributors be liable for any direct,
 * indirect, incidental, special, exemplary, or consequential damages
 * (including, but not limited to, procurement of substitute goods or services;
 * loss of use, data, or profits; or business interruption) however caused
 * and on any theory of liability, whether in contract, strict liability,
 * or tort (including negligence or otherwise) arising in any way out of
 * the use of this software, even if advised of the possibility of such damage.
 */

// Optional exact-order CUDA optimization of _cuda_lsd.cu, 2026-11-24.
// No floating arithmetic is reordered. Hot image planes move to shared memory
// and region coordinates use a lossless packed representation when possible.
// Launch 128 threads, one block per tile, with dynamic shared bytes:
//   pixels <= 5600: 17 * pixels (angles + gradient + used)
//   pixels <=10600:  9 * pixels (angles + used; gradient remains global)
//   otherwise:       0          (original global-plane path).
// There are also 5120 static shared bytes. Maximum combined usage is 100520
// bytes, below 99 KiB. Set CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES (8)
// before launches requiring opt-in shared memory, after checking the device's
// per-block opt-in limit. std_lsd_global is an explicit zero-dynamic fallback.
// Experimental parallel orientation precompute. The additional orientations
// argument is a device float4[pixels * batch], supplied before double *out.
// Its x/y members preserve seed double cos/sin followed by float conversion;
// z/w preserve accepted-neighbor cosf/sinf of the float-converted angle.
// Neither expression uses __cosf/__sinf, sincos, or --use_fast_math.
// Per-pixel values are computed before the existing block synchronization.

constexpr double PI = 3.1415926535897932384626433832795;
constexpr double PRECISE = PI * 22.5 / 180.;
constexpr double UNDEFINED = -1024.;
constexpr int BINS = 1024;
constexpr int LANES = 128;

// OpenCV 5.0.0 scalar fastAtan2 polynomial, core/src/mathfuncs_core.simd.hpp.
// Licensed under Apache-2.0 by the OpenCV project (see _cuda_lsd_LICENSE.txt).
__device__ float fast_angle(float y, float x)
{
    const float k = float(180. / PI);
    const float ax = fabsf(x), ay = fabsf(y);
    const float c = fminf(ax, ay) / (fmaxf(ax, ay) + 0x1p-52f);
    const float c2 = c * c;
    float a = ((((-.04432655554792128f * k) * c2 + .1555786518463281f * k)
               * c2 - .3258083974640975f * k) * c2 + .9997878412794807f * k) * c;
    if (ax < ay) a = 90.f - a;
    if (x < 0.f) a = 180.f - a;
    if (y < 0.f) a = 360.f - a;
    return a;
}

__device__ double radians(float y, float x) { return double(fast_angle(y, x)) * (PI / 180.); }

__device__ double angle_diff(double a, double b)
{
    double difference = a - b;
    while (difference <= -PI) difference += 2 * PI;
    while (difference > PI) difference -= 2 * PI;
    return difference;
}

__device__ double dist_sq(double x, double y, double u, double v)
{
    return (x-u)*(x-u) + (y-v)*(y-v);
}

struct Rect { double x1, y1, x2, y2, width; };

struct Tile {
    int width, height;
    double *angles, *grad;
    unsigned char *used;
    int *region;
    bool packed;
    float4 *orientations;

    __device__ __forceinline__ int x_of(int entry) const
    {
        return packed ? int(unsigned(entry) & 65535u) : entry % width;
    }

    __device__ __forceinline__ int y_of(int entry) const
    {
        return packed ? int(unsigned(entry) >> 16) : entry / width;
    }

    __device__ __forceinline__ int encode(int x, int y) const
    {
        return packed ? int(unsigned(x) | (unsigned(y) << 16)) : y*width+x;
    }

    __device__ __forceinline__ int id_of(int entry) const
    {
        return packed ? y_of(entry)*width+x_of(entry) : entry;
    }

    __device__ int grow(int seed, double tolerance, double &angle)
    {
        angle = angles[seed];
        const float4 seed_orientation = orientations[seed];
        float dx = seed_orientation.x, dy = seed_orientation.y;
        used[seed] = 1;
        region[0] = encode(seed % width, seed / width);
        int length = 1;
        // Search the neighbors in raster order. The running orientation is
        // updated after every accepted pixel, as in OpenCV's region_grow.
        for (int i = 0; i < length; ++i) {
            const int x = x_of(region[i]), y = y_of(region[i]);
            for (int yy = max(y-1, 0); yy <= min(y+1, height-1); ++yy) {
                for (int xx = max(x-1, 0); xx <= min(x+1, width-1); ++xx) {
                    int id = yy * width + xx;
                    double a = angles[id];
                    if (used[id] || a == UNDEFINED) continue;
                    double diff = fabs(angle - a);
                    if (diff > 3 * PI / 2) diff = fabs(diff - 2 * PI);
                    if (diff <= tolerance) {
                        used[id] = 1;
                        region[length++] = encode(xx, yy);
                        const float4 orientation = orientations[id];
                        dx += orientation.z;
                        dy += orientation.w;
                        angle = radians(dy, dx);
                    }
                }
            }
        }
        return length;
    }

    __device__ Rect fit(int count, double angle)
    {
        double x = 0., y = 0., sum = 0.;
        for (int i = 0; i < count; ++i) {
            const int entry = region[i], id = id_of(entry);
            const double weight = grad[id];
            x += double(x_of(entry)) * weight;
            y += double(y_of(entry)) * weight;
            sum += weight;
        }
        x /= sum;
        y /= sum;
        double xx = 0., yy = 0., xy = 0.;
        for (int i = 0; i < count; ++i) {
            const int entry = region[i], id = id_of(entry);
            const double dx = double(x_of(entry))-x, dy = double(y_of(entry))-y, weight = grad[id];
            xx += dy*dy*weight;
            yy += dx*dx*weight;
            xy -= dx*dy*weight;
        }
        double lambda = .5 * (xx + yy - sqrt((xx-yy)*(xx-yy) + 4.*xy*xy));
        double theta = fabs(xx) > fabs(yy) ? radians(float(lambda-xx), float(xy))
                                         : radians(float(xy), float(lambda-yy));
        if (fabs(angle_diff(theta, angle)) > PRECISE) theta += PI;
        double dx = cos(theta), dy = sin(theta);
        double low_l = 0., high_l = 0., low_w = 0., high_w = 0.;
        for (int i = 0; i < count; ++i) {
            const int entry = region[i];
            double xrel = double(x_of(entry))-x, yrel = double(y_of(entry))-y;
            double l = xrel*dx + yrel*dy, w = -xrel*dy + yrel*dx;
            if (l > high_l) high_l = l;
            else if (l < low_l) low_l = l;
            if (w > high_w) high_w = w;
            else if (w < low_w) low_w = w;
        }
        return Rect{x + low_l*dx, y + low_l*dy, x + high_l*dx, y + high_l*dy,
                    fmax(1., high_w-low_w)};
    }

    __device__ double density(Rect r, int count)
    {
        return double(count) / (sqrt(dist_sq(r.x1, r.y1, r.x2, r.y2)) * r.width);
    }

    __device__ bool refine(int seed, Rect &r, int count, double angle)
    {
        if (density(r, count) >= .7) return true;
        const double x = seed % width, y = seed / width;
        const double seed_angle = angles[seed];
        double sum = 0., squares = 0.;
        int n = 0;
        for (int i = 0; i < count; ++i) {
            const int entry = region[i], id = id_of(entry);
            used[id] = 0;
            if (sqrt(dist_sq(x, y, x_of(entry), y_of(entry))) < r.width) {
                double d = angle_diff(angles[id], seed_angle);
                sum += d;
                squares += d*d;
                ++n;
            }
        }
        const double mean = sum / double(n);
        double tau = 2. * sqrt((squares - 2.*mean*sum) / double(n) + mean*mean);
        count = grow(seed, tau, angle);
        if (count < 2) return false;
        r = fit(count, angle);
        double radius = fmax(dist_sq(x, y, r.x1, r.y1), dist_sq(x, y, r.x2, r.y2));
        while (density(r, count) < .7) {
            radius *= .75*.75;
            for (int i = 0; i < count; ++i) {
                const int entry = region[i], id = id_of(entry);
                if (dist_sq(x, y, double(x_of(entry)), double(y_of(entry))) > radius) {
                    used[id] = 0;
                    region[i--] = region[--count];
                }
            }
            if (count < 2) return false;
            r = fit(count, angle);
        }
        return true;
    }
};

template<bool SHARED_PLANES>
__device__ __forceinline__ void lsd_kernel_body(const unsigned char *image, int w, int h, double threshold,
                                   int minimum, int capacity, double *angles, double *grad,
                                   unsigned char *used, int *region, int *sorted, float4 *orientations, double *out)
{
    const int pixels = w*h;
    // A block owns a tile. Region ownership and seed order stay sequential
    // within the tile; independent tiles can be launched in the same grid.
    image += blockIdx.x * pixels;
    angles += blockIdx.x * pixels;
    grad += blockIdx.x * pixels;
    used += blockIdx.x * pixels;
    region += blockIdx.x * pixels;
    sorted += blockIdx.x * pixels;
    orientations += blockIdx.x * pixels;
    out += blockIdx.x * (1+capacity)*5;
    extern __shared__ double dynamic_planes[];
    if (SHARED_PLANES && pixels <= 5600) {
        angles = dynamic_planes;
        grad = angles + pixels;
        used = reinterpret_cast<unsigned char*>(grad + pixels);
    } else if (SHARED_PLANES && pixels <= 10600) {
        angles = dynamic_planes;
        used = reinterpret_cast<unsigned char*>(angles + pixels);
    }
    __shared__ double maxima[LANES];
    __shared__ int counts[BINS];
    double largest = 0.;
    for (int id = threadIdx.x; id < pixels; id += blockDim.x) {
        const int x = id % w, y = id / w;
        used[id] = 0;
        angles[id] = UNDEFINED;
        if (x == w-1 || y == h-1) continue;
        int da = int(image[id+w+1])-int(image[id]);
        int bc = int(image[id+1])-int(image[id+w]);
        int gx = da+bc, gy = da-bc;
        double norm = sqrt((gx*gx + gy*gy)/4.);
        grad[id] = norm;
        if (norm > threshold) {
            const double angle = radians(float(gx), float(-gy));
            angles[id] = angle;
            orientations[id] = make_float4(float(cos(angle)), float(sin(angle)),
                                           cosf(float(angle)), sinf(float(angle)));
            largest = fmax(largest, norm);
        }
    }
    maxima[threadIdx.x] = largest;
    for (int i = threadIdx.x; i < BINS; i += blockDim.x) counts[i] = 0;
    __syncthreads();
    for (int step = LANES/2; step; step /= 2) {
        if (threadIdx.x < step) maxima[threadIdx.x] = fmax(maxima[threadIdx.x], maxima[threadIdx.x+step]);
        __syncthreads();
    }
    const double bin_coef = maxima[0] > 0 ? double(BINS-1)/maxima[0] : 0.;
    for (int id = threadIdx.x; id < pixels; id += blockDim.x)
        if (angles[id] != UNDEFINED) atomicAdd(counts + int(grad[id]*bin_coef), 1);
    __syncthreads();
    if (threadIdx.x != 0) return;
    int size = 0;
    for (int i = BINS-1; i >= 0; --i) {
        const int count = counts[i];
        counts[i] = size;
        size += count;
    }
    // Stable counting sort is equivalent to OpenCV's stable descending sort.
    // Undefined points cannot seed a region, so they can be left out.
    for (int id = 0; id < pixels; ++id)
        if (angles[id] != UNDEFINED) sorted[counts[int(grad[id]*bin_coef)]++] = id;
    Tile tile{w, h, angles, grad, used, region, w <= 65535 && h <= 65535, orientations};
    int lines = 0;
    for (int i = 0; i < size; ++i) {
        const int seed = sorted[i];
        if (used[seed]) continue;
        double angle;
        int count = tile.grow(seed, PRECISE, angle);
        if (count < minimum) continue;
        Rect rec = tile.fit(count, angle);
        if (!tile.refine(seed, rec, count, angle)) continue;
        if (lines < capacity) {
            double *row = out + (1+lines)*5;
            row[0] = float((rec.x1+.5)/.8); row[1] = float((rec.y1+.5)/.8);
            row[2] = float((rec.x2+.5)/.8); row[3] = float((rec.y2+.5)/.8);
            row[4] = rec.width/.8;
        }
        ++lines;
    }
    out[0] = double(lines);
}

extern "C" __global__ void std_lsd(const unsigned char *image, int w, int h, double threshold,
                                   int minimum, int capacity, double *angles, double *grad,
                                   unsigned char *used, int *region, int *sorted, float4 *orientations, double *out)
{
    lsd_kernel_body<true>(image, w, h, threshold, minimum, capacity,
        angles, grad, used, region, sorted, orientations, out);
}

// Same signature as std_lsd. It requires no dynamic shared allocation and is
// available when opt-in shared capacity is unavailable; coordinate packing
// still avoids repeated division in the serial region scans.
extern "C" __global__ void std_lsd_global(const unsigned char *image, int w, int h, double threshold,
                                   int minimum, int capacity, double *angles, double *grad,
                                   unsigned char *used, int *region, int *sorted, float4 *orientations, double *out)
{
    lsd_kernel_body<false>(image, w, h, threshold, minimum, capacity,
        angles, grad, used, region, sorted, orientations, out);
}
