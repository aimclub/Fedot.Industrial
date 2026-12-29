// CPython backend for exactly one audited float32 row. No process-wide hooks.
// The ABI accepts typed, length-checked Python buffers and allocates its outputs.
#define PY_SSIZE_T_CLEAN
#define NOMINMAX
#include <Python.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <vector>

namespace {
constexpr int length = 28752;
constexpr int width = 2875;
constexpr int positions = length - width + 1;

struct Floats {
    Py_buffer view{};
    ~Floats() { if (view.obj) PyBuffer_Release(&view); }

    bool read(PyObject* obj, int count) {
        if (PyObject_GetBuffer(obj, &view, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0)
            return false;
        if (!view.buf || !view.format || std::strcmp(view.format, "f") != 0 ||
            view.ndim != 1 || view.itemsize != sizeof(float) ||
            view.len != count * sizeof(float) || view.shape[0] != count ||
            reinterpret_cast<uintptr_t>(view.buf) % alignof(float)) {
            PyErr_SetString(PyExc_ValueError, "Expected a contiguous, aligned float32 vector of the specified length");
            return false;
        }
        for (int k = 0; k < count; ++k) {
            if (!std::isfinite(data()[k])) {
                PyErr_SetString(PyExc_ValueError, "Nonfinite input");
                return false;
            }
        }
        return true;
    }

    const float* data() const { return static_cast<const float*>(view.buf); }
};

PyObject* export_row(const std::vector<float>& result) {
    return PyByteArray_FromStringAndSize(reinterpret_cast<const char*>(result.data()),
                                        result.size() * sizeof(float));
}

// Four independent left-to-right reductions. Round the centre in PyTorch,
// then accumulate squared differences in double without fused operations.
__m256d widen(const float* x) {
    return _mm256_cvtps_pd(_mm_loadu_ps(x));
}

__m256d accumulate(__m256d sum, __m256d delta) {
    return _mm256_add_pd(sum, _mm256_mul_pd(delta, delta));
}

void window_deviations(const float* x, const float* centre, float* out) {
    int pos = 0;
    for (; pos + 4 <= positions; pos += 4) {
        auto mean = widen(centre + pos);
        auto sum = _mm256_setzero_pd();
        for (int i = 0; i < width; ++i)
            sum = accumulate(sum, _mm256_sub_pd(widen(x + pos + i), mean));
        double values[4];
        _mm256_storeu_pd(values, sum);
        for (int j = 0; j < 4; ++j)
            out[pos + j] = float(std::sqrt(values[j] / width));
    }
    for (; pos < positions; ++pos) {
        double sum = 0;
        for (int i = 0; i < width; ++i) {
            double d = double(x[pos + i]) - centre[pos];
            sum += d * d;
        }
        out[pos] = float(std::sqrt(sum / width));
    }
}

PyObject* rolling(PyObject*, PyObject* args) {
    PyObject *input, *centres;
    if (!PyArg_ParseTuple(args, "OO", &input, &centres)) return nullptr;
    Floats samples, means;
    if (!samples.read(input, length) || !means.read(centres, positions)) return nullptr;
    const auto* x = samples.data();
    // Distinct signs of zero would make a rank ambiguous.
    for (int i = 0; i < length; ++i) {
        if (x[i] == 0 && std::signbit(x[i])) {
            PyErr_SetString(PyExc_ValueError, "Signed zero requires the reference implementation");
            return nullptr;
        }
    }
    try {
        // Column-major output: std, median, maximum, minimum, four pairs of ranks.
        std::vector<float> columns(12 * positions);
        window_deviations(x, means.data(), columns.data());
        std::array<float, width> ordered;
        std::copy_n(x, width, ordered.begin());
        std::sort(ordered.begin(), ordered.end());
        constexpr int ranks[] = {width / 2, width - 1, 0, 143, 144, 718, 719, 2155, 2156, 2730, 2731};
        for (int pos = 0; pos < positions; ++pos) {
            if (pos && x[pos - 1] != x[pos + width - 1]) {
                const auto next = x[pos + width - 1];
                auto it = std::lower_bound(ordered.begin(), ordered.end(), x[pos - 1]);
                if (it == ordered.end() || *it != x[pos - 1]) {
                    PyErr_SetString(PyExc_ValueError, "Sliding rank state mismatch");
                    return nullptr;
                }
                // Rotate only the interval between the old and new rank.
                if (next < *it) {
                    auto first = std::lower_bound(ordered.begin(), it, next);
                    std::move_backward(first, it, it + 1);
                    *first = next;
                } else {
                    auto last = std::upper_bound(it + 1, ordered.end(), next);
                    std::move(it + 1, last, it);
                    *(last - 1) = next;
                }
            }
            for (int j = 0; j < 11; ++j)
                columns[(j + 1) * positions + pos] = ordered[ranks[j]];
        }
        return export_row(columns);
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    }
}

PyObject* prefixes(PyObject*, PyObject* args) {
    PyObject *input, *cumsum, *slopes, *centres;
    if (!PyArg_ParseTuple(args, "OOOO", &input, &cumsum, &slopes, &centres)) return nullptr;
    Floats x, y, slope, mean;
    if (!x.read(input, length) || !y.read(cumsum, length) ||
        !slope.read(slopes, length) || !mean.read(centres, length)) return nullptr;
    try {
        static_assert(length % 4 == 0);
        std::vector<float> result(2 * length);
        for (int k = 0; k < length; k += 4) {
            const auto m = widen(mean.data() + k);
            const auto a = _mm_loadu_ps(slope.data() + k);
            auto upper = _mm_set1_ps(-INFINITY);
            auto lower = _mm_set1_ps(INFINITY);
            auto sum = _mm256_setzero_pd();
            // The first k+1 terms exist in each of these four prefixes.
            for (int i = 0; i <= k; ++i) {
                const auto value = _mm256_set1_pd(x.data()[i]);
                sum = accumulate(sum, _mm256_sub_pd(value, m));
                auto trend = _mm_mul_ps(_mm_set1_ps(float(i + 1)), a);
                auto residual = _mm_sub_ps(_mm_set1_ps(y.data()[i]), trend);
                upper = _mm_max_ps(upper, residual);
                lower = _mm_min_ps(lower, residual);
            }
            double variances[4];
            float hi[4], lo[4];
            _mm256_storeu_pd(variances, sum);
            _mm_storeu_ps(hi, upper);
            _mm_storeu_ps(lo, lower);
            for (int j = 0; j < 4; ++j) {
                const int end = k + j;
                for (int i = k + 1; i <= end; ++i) {
                    double d = double(x.data()[i]) - mean.data()[end];
                    variances[j] += d * d;
                    float residual = y.data()[i] - float(i + 1) * slope.data()[end];
                    hi[j] = std::max(hi[j], residual);
                    lo[j] = std::min(lo[j], residual);
                }
                result[end] = float(std::sqrt(variances[j] / (end + 1)));
                result[length + end] = hi[j] - lo[j];
            }
        }
        return export_row(result);
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    }
}

PyMethodDef methods[] = {
    {"rolling", rolling, METH_VARARGS, "Return standard deviations and order statistics."},
    {"prefixes", prefixes, METH_VARARGS, "Return prefix deviations and detrended ranges."},
    {nullptr, nullptr, 0, nullptr}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_quantile_avx2", nullptr, -1, methods};
}  // namespace

PyMODINIT_FUNC PyInit__quantile_avx2() {
    PyObject* result = PyModule_Create(&module);
    if (result && PyModule_AddIntConstant(result, "ABI", 1) < 0) {
        Py_DECREF(result);
        return nullptr;
    }
    return result;
}
