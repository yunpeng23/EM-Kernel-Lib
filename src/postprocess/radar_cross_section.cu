#include "postprocess/radar_cross_section.cuh"

extern "C" __global__ void radar_cross_section(
    const R* e_inf, R* out, long long K, R e_inc) {
    const long long k = static_cast<long long>(blockIdx.x) * blockDim.x +
                        static_cast<long long>(threadIdx.x);
    if (k >= K) return;
    const R t_re = e_inf[k];
    const R t_im = e_inf[2LL * K + k];
    const R p_re = e_inf[K + k];
    const R p_im = e_inf[3LL * K + k];
    const double t_re_d = static_cast<double>(t_re);
    const double t_im_d = static_cast<double>(t_im);
    const double p_re_d = static_cast<double>(p_re);
    const double p_im_d = static_cast<double>(p_im);
    const double inc = static_cast<double>(e_inc);
    const double four_pi = 12.566370614359172953850573533118011536788677597500423283899778369;
    const double factor = four_pi / (inc * inc);
    const double theta_power = t_re_d * t_re_d + t_im_d * t_im_d;
    const double phi_power = p_re_d * p_re_d + p_im_d * p_im_d;
    out[k] = static_cast<R>(factor * (theta_power + phi_power));
}
