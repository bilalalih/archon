#pragma once
#include <string>
#include "archon/linalg/mat.h"

struct Plan {
  std::string name;
  std::string description;

  double succ_probability = 0.0;
  double fail_probability = 0.0;

  Mat P; // transformation matrix
};
