#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "classes.h"
#include "cmd.h"
#include "defines.h"

// the format is
//
// weights.txt : each line is one neuron and each number is one weight for that
// neuron's inputs and [LAYER] means new layer
//
// biases.txt : each line is one layer and each number is one neuron's bias
//

std::string lastCharacters(const std::string &s, int c);
std::ifstream openFileI(const std::string &path);
std::ofstream openFileO(const std::string &path);
// put input layer sizes and output layer sizes
void generateModel(std::vector<int> &layerSizes, std::mt19937 &rng);
void saveModel(std::vector<layer> &model);
void saveBestModel(std::vector<layer> &model);
void openModel(std::vector<layer> &model);
void openBestModel(std::vector<layer> &model);
void openTrainingData(std::vector<layer> &inputLayers,
                      std::vector<int> &targets, std::string alphabet);
void openValidationData(std::vector<layer> &inputLayers,
                        std::vector<int> &targets, std::string &alphabet);
