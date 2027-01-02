#include "postprocess/near_to_far_field.cuh"

extern "C" __global__ void near_to_far_field(
    const R* e, const R* h, const R* position, const R* normal,
    const R* weight, const R* theta, const R* phi, R* out,
    long long M, long long K, double k_arg, double eta_arg) {
    const long long j = static_cast<long long>(blockIdx.x) * blockDim.x +
                        static_cast<long long>(threadIdx.x);
    if (j >= K) return;

    // Evaluate phase, projections and sums in double precision for both
    // REAL_TYPE=float and REAL_TYPE=double; only the final real planes are
    // cast back to R.
    const double k = static_cast<double>(k_arg);
    const double eta = static_cast<double>(eta_arg);
    const double th = static_cast<double>(theta[j]);
    const double ph = static_cast<double>(phi[j]);
    const double sth = sin(th);
    const double cth = cos(th);
    const double sph = sin(ph);
    const double cph = cos(ph);
    const double rx = sth * cph;
    const double ry = sth * sph;
    const double rz = cth;
    const double tx = cth * cph;
    const double ty = cth * sph;
    const double tz = -sth;
    const double px = -sph;
    const double py = cph;

    double n_re[3] = {0.0, 0.0, 0.0};
    double n_im[3] = {0.0, 0.0, 0.0};
    double l_re[3] = {0.0, 0.0, 0.0};
    double l_im[3] = {0.0, 0.0, 0.0};

    // e and h layout: (2 planes Re/Im, 3 components x/y/z, M samples).
    const long long pstride = 3 * M;

    for (long long m = 0; m < M; ++m) {
        const long long o0 = m;
        const long long o1 = M + m;
        const long long o2 = 2 * M + m;
        const long long q0 = pstride + m;
        const long long q1 = pstride + M + m;
        const long long q2 = pstride + 2 * M + m;

        const double nx = static_cast<double>(normal[o0]);
        const double ny = static_cast<double>(normal[o1]);
        const double nz = static_cast<double>(normal[o2]);

        const double ex_re = static_cast<double>(e[o0]);
        const double ex_im = static_cast<double>(e[q0]);
        const double ey_re = static_cast<double>(e[o1]);
        const double ey_im = static_cast<double>(e[q1]);
        const double ez_re = static_cast<double>(e[o2]);
        const double ez_im = static_cast<double>(e[q2]);

        const double hx_re = static_cast<double>(h[o0]);
        const double hx_im = static_cast<double>(h[q0]);
        const double hy_re = static_cast<double>(h[o1]);
        const double hy_im = static_cast<double>(h[q1]);
        const double hz_re = static_cast<double>(h[o2]);
        const double hz_im = static_cast<double>(h[q2]);

        double j_re[3], j_im[3], m_re[3], m_im[3];
        // J = n x H
        j_re[0] = ny * hz_re - nz * hy_re;
        j_im[0] = ny * hz_im - nz * hy_im;
        j_re[1] = nz * hx_re - nx * hz_re;
        j_im[1] = nz * hx_im - nx * hz_im;
        j_re[2] = nx * hy_re - ny * hx_re;
        j_im[2] = nx * hy_im - ny * hx_im;
        // M_eq = -(n x E)
        m_re[0] = nz * ey_re - ny * ez_re;
        m_im[0] = nz * ey_im - ny * ez_im;
        m_re[1] = nx * ez_re - nz * ex_re;
        m_im[1] = nx * ez_im - nz * ex_im;
        m_re[2] = ny * ex_re - nx * ey_re;
        m_im[2] = ny * ex_im - nx * ey_im;

        const double x = static_cast<double>(position[o0]);
        const double y = static_cast<double>(position[o1]);
        const double z = static_cast<double>(position[o2]);
        const double arg = k * (rx * x + ry * y + rz * z);
        const double sp = sin(arg);
        const double cp = cos(arg);
        const double w = static_cast<double>(weight[m]);
        const double wr = w * cp;
        const double wi = w * sp;

        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            n_re[c] += j_re[c] * wr - j_im[c] * wi;
            n_im[c] += j_re[c] * wi + j_im[c] * wr;
            l_re[c] += m_re[c] * wr - m_im[c] * wi;
            l_im[c] += m_re[c] * wi + m_im[c] * wr;
        }
    }

    const double rdn_re = rx * n_re[0] + ry * n_re[1] + rz * n_re[2];
    const double rdn_im = rx * n_im[0] + ry * n_im[1] + rz * n_im[2];
    const double cross_re[3] = {
        l_re[1] * rz - l_re[2] * ry,
        l_re[2] * rx - l_re[0] * rz,
        l_re[0] * ry - l_re[1] * rx
    };
    const double cross_im[3] = {
        l_im[1] * rz - l_im[2] * ry,
        l_im[2] * rx - l_im[0] * rz,
        l_im[0] * ry - l_im[1] * rx
    };
    const double rvec[3] = {rx, ry, rz};
    double w_re[3], w_im[3];
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        w_re[c] = eta * (n_re[c] - rvec[c] * rdn_re) + cross_re[c];
        w_im[c] = eta * (n_im[c] - rvec[c] * rdn_im) + cross_im[c];
    }

    const double dt_re = w_re[0] * tx + w_re[1] * ty + w_re[2] * tz;
    const double dt_im = w_im[0] * tx + w_im[1] * ty + w_im[2] * tz;
    const double dp_re = w_re[0] * px + w_re[1] * py;
    const double dp_im = w_im[0] * px + w_im[1] * py;

    const double four_pi = 12.56637061435917295385;
    const double alpha = k / four_pi;
    // e_inf layout: (2 planes Re/Im, 2 components theta/phi, K directions).
    out[j] = static_cast<R>(alpha * dt_im);
    out[2 * K + j] = static_cast<R>(-alpha * dt_re);
    out[K + j] = static_cast<R>(alpha * dp_im);
    out[3 * K + j] = static_cast<R>(-alpha * dp_re);
}
