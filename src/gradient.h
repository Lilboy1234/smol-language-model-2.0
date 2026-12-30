#include "classes.h"
#include <vector>

void calculateBiasGradients(std::vector<layer> &model);
void calculateGradients(std::vector<layer> &model, layer &inputLayer);
void updateWeights(std::vector<layer> &model);
void updateBiases(std::vector<layer> &model);
