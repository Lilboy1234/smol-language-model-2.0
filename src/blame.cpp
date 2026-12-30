#include "classes.h"
#include "defines.h"
#include <vector>

void outputLayerBlame(layer &outputLayer, int target) {
  for (int i = 0; i < outputLayer.neurons.size(); i++) {
    float expected = (i == target) ? 1.0f : 0.0f;
    outputLayer.neurons[i].blame = outputLayer.neurons[i].sum - expected;
  }
}

float reluDerivative(float a) { return (a > 0.0f) ? 1.0f : 0.0f; }

void hiddenLayerBlame(std::vector<layer> &model) {
  for (int i = 1; i < model.size(); i++) {
    layer &currentLayer = model[model.size() - i - 1];
    for (int j = 0; j < currentLayer.size(); j++) {
      neuron &currentNeuron = currentLayer.neurons[j];
      float derivative = reluDerivative(currentNeuron.preactivation);

      layer &nextLayer = model[model.size() - i];
      float sum = 0;
      for (int k = 0; k < nextLayer.size(); k++) {
        neuron &nextNeuron = nextLayer.neurons[k];
        float weight = nextNeuron.weights[j];
        sum += weight * nextNeuron.blame;
      }
      currentNeuron.blame = currentNeuron.dropped
                                ? 0.0f
                                : derivative * (sum / (1.0f - DROPOUT_RATE));
    }
  }
}
