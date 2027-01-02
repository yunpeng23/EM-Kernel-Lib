#include "postprocess/s_parameter_extraction.cuh"

namespace {

struct Cx {
    R re;
    R im;
};

__device__ __forceinline__ Cx cx_add(Cx a, Cx b) {
    Cx r; r.re = a.re + b.re; r.im = a.im + b.im; return r;
}

__device__ __forceinline__ Cx cx_sub(Cx a, Cx b) {
    Cx r; r.re = a.re - b.re; r.im = a.im - b.im; return r;
}

__device__ __forceinline__ Cx cx_mul(Cx a, Cx b) {
    Cx r; r.re = a.re * b.re - a.im * b.im; r.im = a.re * b.im + a.im * b.re; return r;
}

__device__ __forceinline__ Cx cx_conj(Cx a) {
    Cx r; r.re = a.re; r.im = -a.im; return r;
}

// Complex overlap (E x h_mode* + e_mode* x H) . n * w for one sample.
__device__ __forceinline__ Cx overlap_sample(
    const Cx* ev, const Cx* hv, const Cx* em, const Cx* hm, const R* nv, R w) {
    Cx ch0 = cx_sub(cx_mul(ev[1], cx_conj(hm[2])), cx_mul(ev[2], cx_conj(hm[1])));
    Cx ch1 = cx_sub(cx_mul(ev[2], cx_conj(hm[0])), cx_mul(ev[0], cx_conj(hm[2])));
    Cx ch2 = cx_sub(cx_mul(ev[0], cx_conj(hm[1])), cx_mul(ev[1], cx_conj(hm[0])));
    Cx ce0 = cx_sub(cx_mul(cx_conj(em[1]), hv[2]), cx_mul(cx_conj(em[2]), hv[1]));
    Cx ce1 = cx_sub(cx_mul(cx_conj(em[2]), hv[0]), cx_mul(cx_conj(em[0]), hv[2]));
    Cx ce2 = cx_sub(cx_mul(cx_conj(em[0]), hv[1]), cx_mul(cx_conj(em[1]), hv[0]));
    Cx t0 = cx_add(ch0, ce0);
    Cx t1 = cx_add(ch1, ce1);
    Cx t2 = cx_add(ch2, ce2);
    Cx s;
    s.re = (t0.re * nv[0] + t1.re * nv[1] + t2.re * nv[2]) * w;
    s.im = (t0.im * nv[0] + t1.im * nv[1] + t2.im * nv[2]) * w;
    return s;
}

__device__ __forceinline__ void load_vec(
    const R* src, long long plane_stride, long long comp_stride, long long base, Cx* dst) {
    for (int c = 0; c < 3; ++c) {
        const long long off = comp_stride * c + base;
        dst[c].re = src[off];
        dst[c].im = src[plane_stride + off];
    }
}

}  // namespace

// Port modal overlap reduction and S-column complex ratio.
// e,h,e_in,h_in,e_out,h_out: (2,3,P,M); normal: (3,P,M); weight: (P,M).
// gridDim.x = P * G where G = groups per port. Block (q,g) with q = blockIdx.x / G
// reduces b_q partials for its strided samples (all q) and a partial (only q == exc).
// Deterministic tree reduction in shared memory; the last ticketed block sums
// partials in fixed index order and writes S_{q,exc} = b_q / a_exc to out (2,P).
extern "C" __global__ void s_parameter_extraction(
    const R* e, const R* h, const R* normal, const R* weight,
    const R* e_in, const R* h_in, const R* e_out, const R* h_out,
    R* scratch_b, R* scratch_a, int* counter, R* out,
    long long P, long long M, long long G, long long exc) {
    __shared__ R bre_buf[1024];
    __shared__ R bim_buf[1024];
    __shared__ int s_last;
    __shared__ R s_are;
    __shared__ R s_aim;

    const int tid = threadIdx.x;
    const long long block = static_cast<long long>(blockIdx.x);
    const long long q = block / G;
    const long long g = block % G;
    const bool is_exc = (q == exc);

    const long long comp_stride = P * M;
    const long long plane_stride = 3 * comp_stride;
    const long long sample0 = q * M;
    const long long step = G * static_cast<long long>(blockDim.x);

    R sbr = R(0), sbi = R(0), sar = R(0), sai = R(0);
    for (long long m = g * static_cast<long long>(blockDim.x) + tid;
         m < M; m += step) {
        const long long base = sample0 + m;
        Cx ev[3], hv[3], emv[3], hmv[3];
        R nv[3];
        load_vec(e, plane_stride, comp_stride, base, ev);
        load_vec(h, plane_stride, comp_stride, base, hv);
        for (int c = 0; c < 3; ++c) {
            nv[c] = normal[comp_stride * c + base];
        }
        const R w = weight[base];

        load_vec(e_out, plane_stride, comp_stride, base, emv);
        load_vec(h_out, plane_stride, comp_stride, base, hmv);
        const Cx ob = overlap_sample(ev, hv, emv, hmv, nv, w);
        sbr += ob.re;
        sbi += ob.im;

        if (is_exc) {
            load_vec(e_in, plane_stride, comp_stride, base, emv);
            load_vec(h_in, plane_stride, comp_stride, base, hmv);
            const Cx oa = overlap_sample(ev, hv, emv, hmv, nv, w);
            sar += oa.re;
            sai += oa.im;
        }
    }

    bre_buf[tid] = sbr;
    bim_buf[tid] = sbi;
    __syncthreads();
    for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
        if (tid < offset) {
            bre_buf[tid] += bre_buf[tid + offset];
            bim_buf[tid] += bim_buf[tid + offset];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const long long idx = q * G + g;
        scratch_b[2 * idx] = bre_buf[0];
        scratch_b[2 * idx + 1] = bim_buf[0];
    }
    __syncthreads();

    // Block-uniform condition: safe to call __syncthreads() inside.
    if (is_exc) {
        bre_buf[tid] = sar;
        bim_buf[tid] = sai;
        __syncthreads();
        for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
            if (tid < offset) {
                bre_buf[tid] += bre_buf[tid + offset];
                bim_buf[tid] += bim_buf[tid + offset];
            }
            __syncthreads();
        }
        if (tid == 0) {
            scratch_a[2 * g] = bre_buf[0];
            scratch_a[2 * g + 1] = bim_buf[0];
        }
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const int ticket = atomicAdd(counter, 1);
        s_last = (ticket == static_cast<int>(gridDim.x) - 1) ? 1 : 0;
    }
    __syncthreads();

    if (s_last) {
        if (tid == 0) {
            R ar = R(0), ai = R(0);
            const volatile R* sa = scratch_a;
            for (long long j = 0; j < G; ++j) {
                ar += sa[2 * j];
                ai += sa[2 * j + 1];
            }
            s_are = R(-0.5) * ar;
            s_aim = R(-0.5) * ai;
        }
        __syncthreads();
        const R are = s_are;
        const R aim = s_aim;
        const R den = are * are + aim * aim;
        const volatile R* sb = scratch_b;
        for (long long qq = tid; qq < P; qq += blockDim.x) {
            R br = R(0), bi = R(0);
            const long long off = 2 * (qq * G);
            for (long long j = 0; j < G; ++j) {
                br += sb[off + 2 * j];
                bi += sb[off + 2 * j + 1];
            }
            br = R(0.5) * br;
            bi = R(0.5) * bi;
            out[qq] = (br * are + bi * aim) / den;
            out[P + qq] = (bi * are - br * aim) / den;
        }
    }
}
