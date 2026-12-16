/* 平滑谱用的小矩阵乘法。
   OpenBLAS 会为这种尺寸拉起几十个线程，启动开销比计算还大。
   这里按行并行，每个核心算一部分频率。 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

/* out = A @ W^T
   A: (nseg, nbin) 行主序
   W: (ncen, nbin) 行主序
   out: (nseg, ncen) 行主序 */
EXPORT void ko_apply(const double *A, const double *W,
                     int nseg, int nbin, int ncen, double *out) {
    int j;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nseg * nbin * ncen > 200000)
#endif
    for (j = 0; j < ncen; ++j) {
        const double *wj = W + (size_t)j * (size_t)nbin;
        int i;
        for (i = 0; i < nseg; ++i) {
            const double *ai = A + (size_t)i * (size_t)nbin;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            int k = 0;
            for (; k + 3 < nbin; k += 4) {
                s0 += ai[k] * wj[k];
                s1 += ai[k + 1] * wj[k + 1];
                s2 += ai[k + 2] * wj[k + 2];
                s3 += ai[k + 3] * wj[k + 3];
            }
            for (; k < nbin; ++k)
                s0 += ai[k] * wj[k];
            out[(size_t)i * (size_t)ncen + (size_t)j] = s0 + s1 + s2 + s3;
        }
    }
}

/* 递归 STA/LTA 的一段。状态可以接着上一段，这样几个月的数据不用整段放进内存。 */
typedef struct {
    double sta;
    double lta;
    int64_t nfed;
    int64_t run_nfed;
    int open;
    int64_t on_sample;
    double open_peak;
} EpsRec;

EXPORT void eps_rec_init(EpsRec *st) {
    st->sta = 0.0;
    st->lta = 1e-300;
    st->nfed = 0;
    st->run_nfed = 0;
    st->open = 0;
    st->on_sample = 0;
    st->open_peak = NAN;
}

EXPORT void eps_rec_feed(
    const double *x, int n,
    int nsta, int nlta, int mute,
    double thr_on, double thr_off,
    EpsRec *st,
    int64_t *on, int64_t *off, double *peak_ratio, int *nfound, int maxn,
    float *bmin, float *bmax, int nbucket, int bucket) {
    double csta = 1.0 / (double)nsta;
    double clta = 1.0 / (double)nlta;
    double icsta = 1.0 - csta;
    double iclta = 1.0 - clta;
    int i;
    if (bucket < 1)
        bucket = 1;
    for (i = 0; i < n; ++i) {
        int64_t g = st->nfed;
        int64_t run = st->run_nfed;
        double a = x[i] * x[i];
        double ratio;
        int b;
        int warmed;
        if (run == 0) {
            st->sta = 0.0;
            st->lta = 1e-300;
            ratio = NAN;
            warmed = 0;
        } else {
            st->sta = csta * a + icsta * st->sta;
            st->lta = clta * a + iclta * st->lta;
            warmed = !(run < mute || run < nlta || st->lta == 0.0);
            ratio = warmed ? st->sta / st->lta : NAN;
        }
        b = (int)(g / (int64_t)bucket);
        if (bmin && warmed && ratio == ratio && b >= 0 && b < nbucket) {
            if (g % bucket == 0 || bmin[b] != bmin[b]) {
                bmin[b] = (float)ratio;
                bmax[b] = (float)ratio;
            } else {
                if ((float)ratio < bmin[b]) bmin[b] = (float)ratio;
                if ((float)ratio > bmax[b]) bmax[b] = (float)ratio;
            }
        }
        if (!st->open) {
            if (warmed && ratio == ratio && ratio >= thr_on && *nfound < maxn) {
                st->open = 1;
                st->on_sample = g;
                st->open_peak = ratio;
            }
        } else {
            if (warmed && ratio == ratio && (!(st->open_peak == st->open_peak) || ratio > st->open_peak))
                st->open_peak = ratio;
            if (warmed && ratio == ratio && ratio < thr_off) {
                if (*nfound < maxn) {
                    on[*nfound] = st->on_sample;
                    off[*nfound] = g;
                    if (peak_ratio)
                        peak_ratio[*nfound] = st->open_peak;
                    (*nfound)++;
                }
                st->open = 0;
                st->open_peak = NAN;
            }
        }
        st->nfed = g + 1;
        st->run_nfed = run + 1;
    }
}
