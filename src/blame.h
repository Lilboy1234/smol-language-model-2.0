#include "classes.h"
#include <vector>

void outputLayerBlame(layer &outputLayer, int target);
float reluDerivative(float a);
void hiddenLayerBlame(std::vector<layer> &model);
