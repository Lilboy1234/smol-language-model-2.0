#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>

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

std::string lastCharacters(const std::string &s, int c) {
  if (c <= 0)
    return "";
  if (s.size() < c) {
    return std::string(c - s.size(), ' ') + s;
  }
  return s.substr(s.size() - c);
}

std::ifstream openFileI(const std::string &path) {
  std::ifstream f(path);
  if (f.is_open()) {
    return f;
  } else {
    std::cerr << "failed opening file | path : " << path << "\n";
    std::exit(3);
  }
}
std::ofstream openFileO(const std::string &path) {
  std::ofstream f(path);
  if (f.is_open()) {
    return f;
  } else {
    std::cerr << "failed opening file | path : " << path << "\n";
    std::exit(3);
  }
}

// put input layer sizes and output layer sizes
void generateModel(std::vector<int> &layerSizes, std::mt19937 &rng) {
  cmd("mkdir SLM2 && touch SLM2/weights.txt SLM2/biases.txt");

  std::ofstream weights_file = openFileO("SLM2/weights.txt");
  std::ofstream biases_file = openFileO("SLM2/biases.txt");

  int layerAmount = layerSizes.size();

  // weights
  for (int i = 1; i < layerAmount; i++) {
    int prevSize = layerSizes[i - 1];
    int size = layerSizes[i];

    float limit = std::sqrt(6.0f / prevSize);
    std::uniform_real_distribution<float> weights(-limit, limit);

    for (int j = 0; j < size; j++) {
      biases_file << 0.0f << (j + 1 < size ? " " : "");
    }
    biases_file << "\n";

    weights_file << "[LAYER]\n";
    for (int j = 0; j < size; j++) {
      for (int k = 0; k < prevSize; k++) {
        weights_file << weights(rng) << (k + 1 < prevSize ? " " : "");
      }
      weights_file << "\n";
    }
  }

  weights_file.close();
  biases_file.close();

  cmd("cp -r SLM2/ SLM2_best/");
  cmd("zip -q -r SLM2.model SLM2/");
  cmd("rm -rf SLM2/");
  cmd("zip -q -r SLM2_best.model SLM2_best/");
  cmd("rm -rf SLM2_best/");
}

void saveModel(std::vector<layer> &model) {
  cmd("unzip -q SLM2.model");

  std::ofstream weights_file = openFileO("SLM2/weights.txt");
  std::ofstream biases_file = openFileO("SLM2/biases.txt");

  int layerAmount = model.size();

  for (int i = 0; i < layerAmount; i++) {
    int prevSize = model[i].neurons[0].weights.size();
    int size = model[i].neurons.size();

    for (int j = 0; j < size; j++) {
      biases_file << model[i].neurons[j].bias << (j + 1 < size ? " " : "");
    }
    biases_file << "\n";

    weights_file << "[LAYER]\n";
    for (int j = 0; j < size; j++) {
      for (int k = 0; k < prevSize; k++) {
        weights_file << model[i].neurons[j].weights[k]
                     << (k + 1 < prevSize ? " " : "");
      }
      weights_file << "\n";
    }
  }

  weights_file.close();
  biases_file.close();

  cmd("zip -q -r SLM2.model SLM2/");
  cmd("rm -rf SLM2/");
}

void saveBestModel(std::vector<layer> &model) {
  cmd("unzip -q SLM2_best.model");

  std::ofstream weights_file = openFileO("SLM2_best/weights.txt");
  std::ofstream biases_file = openFileO("SLM2_best/biases.txt");

  int layerAmount = model.size();

  for (int i = 0; i < layerAmount; i++) {
    int prevSize = model[i].neurons[0].weights.size();
    int size = model[i].neurons.size();

    for (int j = 0; j < size; j++) {
      biases_file << model[i].neurons[j].bias << (j + 1 < size ? " " : "");
    }
    biases_file << "\n";

    weights_file << "[LAYER]\n";
    for (int j = 0; j < size; j++) {
      for (int k = 0; k < prevSize; k++) {
        weights_file << model[i].neurons[j].weights[k]
                     << (k + 1 < prevSize ? " " : "");
      }
      weights_file << "\n";
    }
  }

  weights_file.close();
  biases_file.close();

  cmd("zip -q -r SLM2_best.model SLM2_best/");
  cmd("rm -rf SLM2_best/");
}

void openModel(std::vector<layer> &model) {
  cmd("unzip -q SLM2.model");

  std::ifstream weights_file = openFileI("SLM2/weights.txt");
  std::ifstream biases_file = openFileI("SLM2/biases.txt");
  std::string line;

  // weights
  int layerCounter = -1; // cuz [LAYER] on first line
  int neuronCounter = 0;
  while (std::getline(weights_file, line)) {
    if (line[0] == '[') {
      model.emplace_back();
      layerCounter++;
      neuronCounter = 0;
    } else {
      model[layerCounter].neurons.emplace_back();
      std::istringstream lineStream(line);
      std::string weightString;
      while (std::getline(lineStream, weightString, ' ')) {
        model[layerCounter].neurons[neuronCounter].weights.push_back(
            std::stof(weightString));
      }
      neuronCounter++;
    }
  }

  // biases
  layerCounter = 0;
  while (std::getline(biases_file, line)) {
    std::istringstream lineStream(line);
    std::string biasString;
    neuronCounter = 0;
    while (std::getline(lineStream, biasString, ' ')) {
      model[layerCounter].neurons[neuronCounter].bias = std::stof(biasString);
      neuronCounter++;
    }
    layerCounter++;
  }

  weights_file.close();
  biases_file.close();

  // cleanup
  cmd("rm -rf SLM2/");
}

void openBestModel(std::vector<layer> &model) {
  cmd("unzip -q SLM2_best.model");

  std::ifstream weights_file = openFileI("SLM2_best/weights.txt");
  std::ifstream biases_file = openFileI("SLM2_best/biases.txt");
  std::string line;

  // weights
  int layerCounter = -1; // cuz [LAYER] on first line
  int neuronCounter = 0;
  while (std::getline(weights_file, line)) {
    if (line[0] == '[') {
      model.emplace_back();
      layerCounter++;
      neuronCounter = 0;
    } else {
      model[layerCounter].neurons.emplace_back();
      std::istringstream lineStream(line);
      std::string weightString;
      while (std::getline(lineStream, weightString, ' ')) {
        model[layerCounter].neurons[neuronCounter].weights.push_back(
            std::stof(weightString));
      }
      neuronCounter++;
    }
  }

  // biases
  layerCounter = 0;
  while (std::getline(biases_file, line)) {
    std::istringstream lineStream(line);
    std::string biasString;
    neuronCounter = 0;
    while (std::getline(lineStream, biasString, ' ')) {
      model[layerCounter].neurons[neuronCounter].bias = std::stof(biasString);
      neuronCounter++;
    }
    layerCounter++;
  }

  weights_file.close();
  biases_file.close();

  // cleanup
  cmd("rm -rf SLM2_best/");
}

void openTrainingData(std::vector<layer> &inputLayers,
                      std::vector<int> &targets, std::string alphabet) {
  if (!std::filesystem::exists("training_data.txt")) {
    std::cerr << "no training data found\n";
    std::exit(3);
  }

  std::ifstream training_file = openFileI("training_data.txt");

  std::string line;
  while (getline(training_file, line)) {
    line.push_back('\x03');
    if (line.size() < 2) {
      continue;
    }
    std::vector<std::string> inputStrings;
    for (int i = 1; i < line.size(); i++) {
      std::string inputString = line.substr(0, line.size() - i);
      inputStrings.push_back(lastCharacters(inputString, CONTEXT_SIZE));
      layer inputLayer;
      for (int j = 0; j < inputStrings.back().size(); j++) {
        for (int k = 0; k < alphabet.size(); k++) {
          inputLayer.neurons.emplace_back();
          inputLayer.neurons.back().sum =
              (inputStrings.back()[j] == alphabet[k]) ? 1.0f : 0.0f;
        }
      }
      int alphabetIndex = alphabet.find(line[line.size() - i]);
      if (alphabetIndex == std::string::npos) {
        std::cerr << "training data includes character not in alphabet\n";
        std::exit(5);
      }
      targets.push_back(alphabetIndex);
      inputLayers.push_back(inputLayer);
    }
  }
}

void openValidationData(std::vector<layer> &inputLayers,
                        std::vector<int> &targets, std::string &alphabet) {
  if (!std::filesystem::exists("validation_data.txt")) {
    std::cerr << "no training data found\n";
    std::exit(3);
  }

  std::ifstream training_file = openFileI("validation_data.txt");

  std::string line;
  while (getline(training_file, line)) {
    line.push_back('\x03');
    if (line.size() < 2) {
      continue;
    }
    std::vector<std::string> inputStrings;
    for (int i = 1; i < line.size(); i++) {
      std::string inputString = line.substr(0, line.size() - i);
      inputStrings.push_back(lastCharacters(inputString, CONTEXT_SIZE));
      layer inputLayer;
      for (int j = 0; j < inputStrings.back().size(); j++) {
        for (int k = 0; k < alphabet.size(); k++) {
          inputLayer.neurons.emplace_back();
          inputLayer.neurons.back().sum =
              (inputStrings.back()[j] == alphabet[k]) ? 1.0f : 0.0f;
        }
      }
      int alphabetIndex = alphabet.find(line[line.size() - i]);
      if (alphabetIndex == std::string::npos) {
        std::cerr << "training data includes character not in alphabet\n";
        std::exit(5);
      }
      targets.push_back(alphabetIndex);
      inputLayers.push_back(inputLayer);
    }
  }
}
