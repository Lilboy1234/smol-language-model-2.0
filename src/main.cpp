#include "blame.h"
#include "classes.h"
#include "defines.h"
#include "file.h"
#include "gradient.h"

// termios stuff

#include <fcntl.h>
#include <termios.h>
#include <unistd.h>

termios oldSettings;

void enableRawInput() {
  termios newSettings;

  tcgetattr(STDIN_FILENO, &oldSettings);

  newSettings = oldSettings;
  newSettings.c_lflag &= ~(ICANON | ECHO);

  tcsetattr(STDIN_FILENO, TCSANOW, &newSettings);
}

void disableRawInput() { tcsetattr(STDIN_FILENO, TCSANOW, &oldSettings); }

bool quitPressed() {
  char input;

  int oldFlags = fcntl(STDIN_FILENO, F_GETFL, 0);
  fcntl(STDIN_FILENO, F_SETFL, oldFlags | O_NONBLOCK);

  bool pressed = (read(STDIN_FILENO, &input, 1) == 1 && input == 'q');

  fcntl(STDIN_FILENO, F_SETFL, oldFlags);

  return pressed;
}
// termios stuff

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <string.h>

// loss : -log(correct answer probablity)
// activiation : std::max(0.0f, neuron logit)

layer &forwardPass(std::vector<layer> &model, layer &inputLayer, bool training,
                   std::mt19937 &rng) {
  for (int i = 0; i < model.size() + 1; i++) {
    layer &currentLayer = (i == 0) ? inputLayer : model[i - 1];
    for (int j = 0; j < currentLayer.neurons.size(); j++) {
      neuron &currentNeuron = currentLayer.neurons[j];
      if (i > 0) {
        currentNeuron.sum += currentNeuron.bias;
      }
      if (i < model.size()) {
        if (i > 0) {
          currentNeuron.preactivation = currentNeuron.sum;
          currentNeuron.sum = std::max(0.0f, currentNeuron.sum);

          if (training) {
            std::bernoulli_distribution keep(1.0f - DROPOUT_RATE);

            if (keep(rng)) {
              currentNeuron.sum /= (1.0f - DROPOUT_RATE);
            } else {
              currentNeuron.sum = 0.0f;
              currentNeuron.dropped = true;
            }
          }
        }
        for (int k = 0; k < model[i].neurons.size(); k++) {
          neuron &nextNeuron = model[i].neurons[k];
          if (j >= nextNeuron.weights.size()) {
            std::cerr << "Out of bounds at i=" << i << " j=" << j
                      << " weights.size()=" << nextNeuron.weights.size()
                      << "\n";
            std::exit(1);
          }
          float weight = nextNeuron.weights[j];
          nextNeuron.sum += weight * currentNeuron.sum;
        }
      }
    }
  }
  return model.back();
}

void resetModel(std::vector<layer> &model) {
  for (int i = 0; i < model.size(); i++) {
    model[i].reset();
  }
}

void softmax(layer &outputLayer, float temp) {
  float max = -INFINITY;
  for (int i = 0; i < outputLayer.size(); i++) {
    max = std::max(max, outputLayer.neurons[i].sum);
  }
  float total = 0.0f;
  for (int i = 0; i < outputLayer.size(); i++) {
    outputLayer.neurons[i].sum =
        std::exp((outputLayer.neurons[i].sum - max) / temp);
    total += outputLayer.neurons[i].sum;
  }
  for (int i = 0; i < outputLayer.size(); i++) {
    outputLayer.neurons[i].sum /= total;
  }
}

char chooseCharacter(layer &outputLayer, const std::string &alphabet) {
  int bestIndex = 0;
  for (int i = 0; i < outputLayer.neurons.size(); i++) {
    if (outputLayer.neurons[bestIndex].sum < outputLayer.neurons[i].sum) {
      bestIndex = i;
    }
  }
  return alphabet[bestIndex];
}

char chooseCharacterRandom(layer &outputLayer, const std::string &alphabet,
                           std::mt19937 &rng) {
  std::uniform_real_distribution<float> random(0.0f, 1.0f);
  float randomNum = random(rng);
  float sum = 0;
  for (int i = 0; i < outputLayer.neurons.size(); i++) {
    sum += outputLayer.neurons[i].sum;
    if (randomNum < sum) {
      return alphabet[i];
    }
  }
  return alphabet.back(); // end of text so if it repeatly does end of text this
                          // is the problem
}

float calculateLoss(float correctProb) {
  correctProb = std::max(correctProb, 1e-9f);
  return -log(correctProb);
}

float calculateValidationLoss(std::vector<layer> &inputLayers,
                              std::vector<int> &targets,
                              std::vector<layer> &model,
                              const std::string &alphabet, std::mt19937 &rng) {
  float lowestProb = 1.0f;
  float highestProb = 0.0f;
  float totalProb = 0.0f;
  int totalCounter = 0;
  int successCounter = 0;
  float totalLoss = 0.0f;
  int confidentCounter = 0;
  int confidentCorrect = 0;

  for (int i = 0; i < inputLayers.size(); i++) {
    layer &outputLayer = forwardPass(model, inputLayers[i], false, rng);
    softmax(outputLayer, 1.0f);

    float probability = outputLayer.neurons[targets[i]].sum;

    lowestProb = std::min(lowestProb, probability);
    highestProb = std::max(highestProb, probability);
    totalProb += probability;

    float loss = calculateLoss(probability);
    totalLoss += loss;

    char chosenCharacter = chooseCharacter(outputLayer, alphabet);
    int charIndex = alphabet.find(chosenCharacter);
    bool success = (charIndex == targets[i]);
    successCounter += success ? 1 : 0;
    totalCounter++;

    float confidence = 0.0f;

    for (int j = 0; j < outputLayer.size(); j++) {
      confidence = std::max(confidence, outputLayer.neurons[j].sum);
    }

    if (confidence >= 0.8f) {
      confidentCounter++;
      if (success) {
        confidentCorrect++;
      }
    }

    resetModel(model);
  }
  std::cout << "successes : " << successCounter << "/" << totalCounter << "\n"
            << "average loss : " << totalLoss / inputLayers.size() << "\n";
  std::cout << "confident predictions: " << confidentCorrect << "/"
            << confidentCounter << "\n\n";
  return totalLoss / inputLayers.size();
}

int main(int argc, char *argv[]) {
  bool training = false;
  bool prompting = false;
  bool validating = false;

  if (argc < 3) {
    std::cout << "argument pls train or prompt and a input\n";
    return 2;
  } else if (strcmp(argv[1], "train") == 0) {
    training = true;
  } else if (strcmp(argv[1], "prompt") == 0) {
    prompting = true;
  } else if (strcmp(argv[1], "validate") == 0) {
    validating = true;
  } else {
    std::cout << "invalid arguments\n";
    return 2;
  }

  std::random_device rd;
  std::mt19937 rng(rd());

  std::string alphabet = "aAbBcCdDeEfFgGhHiIjJkKlLmMnNoOpPqQrRsStTuUvVwWxXyYzZ "
                         ",.?!+1234567890\x03";
  char endOfText = alphabet[alphabet.size() - 1];

  if (!std::filesystem::exists("SLM2_best.model")) {
    std::vector<int> layerSizes;
    layerSizes.push_back(CONTEXT_SIZE * alphabet.size());
    int neuronsPerLayer = 64;
    int hiddenLayerAmount = 2;
    for (int i = 0; i < hiddenLayerAmount; i++) {
      layerSizes.push_back(neuronsPerLayer);
    }
    layerSizes.push_back(alphabet.size());
    generateModel(layerSizes, rng);
  }

  std::vector<layer> model;
  openBestModel(model);

  if (training) {
    std::vector<layer> inputLayers;
    std::vector<int> targets;
    openTrainingData(inputLayers, targets, alphabet);
    std::vector<layer> validationInputs;
    std::vector<int> validationTargets;
    openValidationData(validationInputs, validationTargets, alphabet);

    int successCounter = 0;
    int totalCounter = 0;
    float totalLoss = 0;
    float bestValidationLoss = calculateValidationLoss(
        validationInputs, validationTargets, model, alphabet, rng);
    enableRawInput();
    int epochsWithoutBest = 0;

    for (int epoch = 0; epoch < std::stoi(argv[2]); epoch++) {
      std::vector<int> indices(inputLayers.size());
      std::iota(indices.begin(), indices.end(), 0);
      std::shuffle(indices.begin(), indices.end(), rng);
      for (int i = 0; i < inputLayers.size(); i++) {
        int index = indices[i];
        layer &inputLayer = inputLayers[index];
        int target = targets[index];
        if (quitPressed()) {
          disableRawInput();
          saveModel(model);
          std::cout << "\nuser quit signal recieved\n";
          return 0;
        }

        layer &outputLayer = forwardPass(model, inputLayer, true, rng);
        softmax(outputLayer, 1.0f);

        char chosenCharacter = chooseCharacter(outputLayer, alphabet);
        int charIndex = alphabet.find(chosenCharacter);

        bool success = (charIndex == target);

        successCounter += success ? 1 : 0;
        totalCounter++;

        float loss = calculateLoss(outputLayer.neurons[target].sum);
        totalLoss += loss;

        outputLayerBlame(outputLayer, target);
        hiddenLayerBlame(model);

        calculateGradients(model, inputLayer);
        calculateBiasGradients(model);

        updateWeights(model);
        updateBiases(model);

        resetModel(model);
      }
      std::cout << "epoch " << epoch + 1 << "\n"
                << "successes : " << successCounter << "/" << totalCounter
                << "\n"
                << "average loss : " << totalLoss / totalCounter << "\n";
      float validationLoss = calculateValidationLoss(
          validationInputs, validationTargets, model, alphabet, rng);
      if (validationLoss < bestValidationLoss) {
        saveBestModel(model);
        bestValidationLoss = validationLoss;
        epochsWithoutBest = 0;
      } else {
        epochsWithoutBest++;
      }
      totalLoss = 0.0f;
      successCounter = 0;
      totalCounter = 0;
    }
  } else if (prompting) {
    std::string prompt = argv[2];
    std::string context = lastCharacters(prompt, CONTEXT_SIZE);
    for (int step = 0; step < 300; step++) {
      std::vector<float> inputNumbers;
      for (int i = 0; i < context.size(); i++) {
        for (int j = 0; j < alphabet.size(); j++) {
          inputNumbers.push_back((context[i] == alphabet[j]) ? 1.0f : 0.0f);
        }
      }
      layer inputLayer;
      for (int i = 0; i < inputNumbers.size(); i++) {
        inputLayer.neurons.emplace_back();
        inputLayer.neurons[i].sum = inputNumbers[i];
      }
      layer &outputLayer = forwardPass(model, inputLayer, false, rng);
      softmax(outputLayer, 0.5f);

      char winner = chooseCharacterRandom(outputLayer, alphabet, rng);
      if (winner == endOfText) {
        break;
      }
      std::cout << winner << std::flush;
      context.erase(0, 1);
      context.push_back(winner);
      resetModel(model);
    }
    std::cout << "\n";
  } else {
    std::vector<layer> validationInputs;
    std::vector<int> validationTargets;
    openValidationData(validationInputs, validationTargets, alphabet);
    for (int i = 0; i < std::stoi(argv[2]); i++) {
      float averageLoss = calculateValidationLoss(
          validationInputs, validationTargets, model, alphabet, rng);
    }
  }
  disableRawInput();
  return 0;
}
