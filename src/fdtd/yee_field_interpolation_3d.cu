#include "fdtd/yee_field_interpolation_3d.cuh"

namespace {
__device__ __forceinline__ float floor_to_integer(float value) {
    return floorf(value);
}

__device__ __forceinline__ double floor_to_integer(double value) {
    return floor(value);
}

__device__ __forceinline__ long long periodic_base_index(R floor_coordinate, long long size) {
    // Keep the integer cast in range; very large coordinates fall back to fmod.
    const R limit = static_cast<R>(8000000000000000000.0);
    R remainder;
    if (floor_coordinate >= -limit && floor_coordinate <= limit) {
        const long long index = static_cast<long long>(floor_coordinate);
        const long long mod = index % size;
        return mod < 0 ? mod + size : mod;
    }
    remainder = fmod(floor_coordinate, static_cast<R>(size));
    if (remainder < 0) remainder += static_cast<R>(size);
    return static_cast<long long>(remainder);
}
}

extern "C" __global__ void yee_field_interpolation_3d(
    const R* __restrict__ field,
    const R* __restrict__ points,
    R* __restrict__ out,
    long long nx,
    long long ny,
    long long nz,
    long long N,
    R dx,
    R dy,
    R dz,
    R ox,
    R oy,
    R oz,
    long long magnetic) {
    const long long p = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= N) return;

    const R px = points[3 * p];
    const R py = points[3 * p + 1];
    const R pz = points[3 * p + 2];

    const long long syz = ny * nz;
    const long long plane = nx * syz;

    for (long long c = 0; c < 3; ++c) {
        const bool half_x = magnetic ? (c != 0) : (c == 0);
        const bool half_y = magnetic ? (c != 1) : (c == 1);
        const bool half_z = magnetic ? (c != 2) : (c == 2);
        const R off_x = half_x ? static_cast<R>(0.5) : static_cast<R>(0.0);
        const R off_y = half_y ? static_cast<R>(0.5) : static_cast<R>(0.0);
        const R off_z = half_z ? static_cast<R>(0.5) : static_cast<R>(0.0);

        const R ux = (px - ox) / dx - off_x;
        const R uy = (py - oy) / dy - off_y;
        const R uz = (pz - oz) / dz - off_z;

        const R flx = floor_to_integer(ux);
        const R fly = floor_to_integer(uy);
        const R flz = floor_to_integer(uz);

        const R fx = ux - flx;
        const R fy = uy - fly;
        const R fz = uz - flz;

        const long long ib = periodic_base_index(flx, nx);
        const long long jb = periodic_base_index(fly, ny);
        const long long kb = periodic_base_index(flz, nz);
        const long long i1 = (ib + 1 == nx) ? 0 : ib + 1;
        const long long j1 = (jb + 1 == ny) ? 0 : jb + 1;
        const long long k1 = (kb + 1 == nz) ? 0 : kb + 1;

        const long long o000 = ib * syz + jb * nz + kb;
        const long long o001 = o000 + (k1 - kb);
        const long long o010 = o000 + (j1 - jb) * nz;
        const long long o011 = o010 + (k1 - kb);
        const long long o100 = o000 + (i1 - ib) * syz;
        const long long o101 = o100 + (k1 - kb);
        const long long o110 = o100 + (j1 - jb) * nz;
        const long long o111 = o110 + (k1 - kb);

        const R wx0 = static_cast<R>(1) - fx;
        const R wx1 = fx;
        const R wy0 = static_cast<R>(1) - fy;
        const R wy1 = fy;
        const R wz0 = static_cast<R>(1) - fz;
        const R wz1 = fz;

        const R w000 = (wx0 * wy0) * wz0;
        const R w001 = (wx0 * wy0) * wz1;
        const R w010 = (wx0 * wy1) * wz0;
        const R w011 = (wx0 * wy1) * wz1;
        const R w100 = (wx1 * wy0) * wz0;
        const R w101 = (wx1 * wy0) * wz1;
        const R w110 = (wx1 * wy1) * wz0;
        const R w111 = (wx1 * wy1) * wz1;

        const R* f = field + c * plane;
        const R value =
            w000 * f[o000] +
            w001 * f[o001] +
            w010 * f[o010] +
            w011 * f[o011] +
            w100 * f[o100] +
            w101 * f[o101] +
            w110 * f[o110] +
            w111 * f[o111];

        out[c * N + p] = value;
    }
}
