#pragma once
#include <string>
#include "linalg/mat.h"

struct Plan {
  std::string name;
  std::string description;
  Mat P; // transformation
};
