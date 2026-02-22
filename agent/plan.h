#pragma once
#include <string>
#include "linalg/mat.h"

struct Plan {
  std::string name;
  std::string description;

  double succ_probability = 0.0;
  double fail_probability = 0.0;

  Mat P; // transformation matrix
};
