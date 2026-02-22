#pragma once
#include <vector>
#include <cassert>
#include <cmath>
#include <ostream>
#include "vec.h"

struct Mat {
  // Row-major storage: data[r*cols + c]
  size_t rows = 0;
  size_t cols = 0;
  std::vector<double> data;

  Mat() = default;
  Mat(size_t r, size_t c, double fill = 0.0) : rows(r), cols(c), data(r*c, fill) {}

  double& operator()(size_t r, size_t c) { return data[r*cols + c]; }
  double  operator()(size_t r, size_t c) const { return data[r*cols + c]; }

  static Mat identity(size_t n) {
    Mat I(n, n, 0.0);
    for (size_t i = 0; i < n; ++i) I(i, i) = 1.0;
    return I;
  }

  Vec operator*(const Vec& x) const {
    assert(cols == x.size());
    Vec y(rows, 0.0);
    for (size_t r = 0; r < rows; ++r) {
      double s = 0.0;
      for (size_t c = 0; c < cols; ++c) s += (*this)(r, c) * x[c];
      y[r] = s;
    }
    return y;
  }

  Mat operator*(const Mat& m) const {
    assert(cols == m.rows);
    Mat out(rows, m.cols, 0.0);
    for (size_t r = 0; r < rows; ++r) {
      for (size_t k = 0; k < cols; ++k) {
        const double a = (*this)(r, k);
        for (size_t c = 0; c < m.cols; ++c) {
          out(r, c) += a * m(k, c);
        }
      }
    }
    return out;
  }

  // Optional: 2D rotation convenience
  static Mat rotation2(double theta_rad) {
    Mat R(2,2,0.0);
    const double ct = std::cos(theta_rad);
    const double st = std::sin(theta_rad);
    R(0,0) = ct;  R(0,1) = -st;
    R(1,0) = st;  R(1,1) =  ct;
    return R;
  }
};

inline std::ostream& operator<<(std::ostream& os, const Mat& M) {
  os << "Mat(" << M.rows << "x" << M.cols << ")[";
  for (size_t r = 0; r < M.rows; ++r) {
    os << (r == 0 ? "" : " ");
    os << "[";
    for (size_t c = 0; c < M.cols; ++c) {
      os << M(r,c);
      if (c + 1 < M.cols) os << ",";
    }
    os << "]";
    if (r + 1 < M.rows) os << "\n";
  }
  os << "]";
  return os;
}
