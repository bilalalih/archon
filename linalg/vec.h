#pragma once
#include <vector>
#include <cmath>
#include <cassert>
#include <initializer_list>
#include <ostream>

struct Vec {
  std::vector<double> v;

  Vec() = default;
  explicit Vec(size_t n, double fill = 0.0) : v(n, fill) {}
  Vec(std::initializer_list<double> init) : v(init) {}

  size_t size() const { return v.size(); }
  double& operator[](size_t i) { return v[i]; }
  double  operator[](size_t i) const { return v[i]; }

  void assert_same_size(const Vec& rhs) const {
    assert(v.size() == rhs.v.size());
  }

  Vec operator+(const Vec& rhs) const {
    assert_same_size(rhs);
    Vec out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = v[i] + rhs[i];
    return out;
  }

  Vec operator-(const Vec& rhs) const {
    assert_same_size(rhs);
    Vec out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = v[i] - rhs[i];
    return out;
  }

  Vec operator*(double s) const {
    Vec out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = v[i] * s;
    return out;
  }

  Vec& operator+=(const Vec& rhs) {
    assert_same_size(rhs);
    for (size_t i = 0; i < v.size(); ++i) v[i] += rhs[i];
    return *this;
  }

  Vec& operator-=(const Vec& rhs) {
    assert_same_size(rhs);
    for (size_t i = 0; i < v.size(); ++i) v[i] -= rhs[i];
    return *this;
  }

  double dot(const Vec& rhs) const {
    assert_same_size(rhs);
    double s = 0.0;
    for (size_t i = 0; i < v.size(); ++i) s += v[i] * rhs[i];
    return s;
  }

  double norm2() const { return dot(*this); }
  double norm() const { return std::sqrt(norm2()); }

  Vec normalized(double eps = 1e-12) const {
    double n = norm();
    if (n < eps) return *this;
    return (*this) * (1.0 / n);
  }
};

inline std::ostream& operator<<(std::ostream& os, const Vec& x) {
  os << "Vec(";
  for (size_t i = 0; i < x.size(); ++i) {
    os << x[i];
    if (i + 1 < x.size()) os << ",";
  }
  os << ")";
  return os;
}
