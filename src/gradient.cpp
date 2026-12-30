#include "classes.h"
#include "defines.h"
#include <vector>

void calculateBiasGradients(std::vector<layer> &model) {
  for (int i = 0; i < model.size(); i++) {
    layer &currentLayer = model[i];
    for (int j = 0; j < currentLayer.size(); j++) {
      neuron &currentNeuron = currentLayer.neurons[j];
      currentNeuron.biasGradient = currentNeuron.blame;
    }
  }
}

void calculateGradients(std::vector<layer> &model, layer &inputLayer) {
  for (int i = 0; i < model.size(); i++) {
    layer &prevLayer = (i == 0) ? inputLayer : model[i - 1];
    layer &currentLayer = model[i];
    for (int j = 0; j < currentLayer.size(); j++) {
      neuron &currentNeuron = currentLayer.neurons[j];
      for (int k = 0; k < currentNeuron.weights.size(); k++) {
        neuron &prevNeuron = prevLayer.neurons[k];
        float input = prevNeuron.sum;
        currentNeuron.gradients.push_back(currentNeuron.blame * input);
      }
    }
  }
}

void updateWeights(std::vector<layer> &model) {
  for (int i = 0; i < model.size(); i++) {
    layer &currentLayer = model[i];
    for (int j = 0; j < currentLayer.size(); j++) {
      neuron &currentNeuron = currentLayer.neurons[j];
      for (int k = 0; k < currentNeuron.weights.size(); k++) {
        currentNeuron.weights[k] -=
            LEARNING_RATE * (currentNeuron.gradients[k] +
                             WEIGHT_DECAY * currentNeuron.weights[k]);
      }
    }
  }
}

void updateBiases(std::vector<layer> &model) {
  for (int i = 0; i < model.size(); i++) {
    layer &currentLayer = model[i];
    for (int j = 0; j < currentLayer.size(); j++) {
      neuron &currentNeuron = currentLayer.neurons[j];
      currentNeuron.bias -= LEARNING_RATE * currentNeuron.biasGradient;
    }
  }
}
