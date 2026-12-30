#pragma once
#include <vector>

class neuron {
public:
  std::vector<float> weights;
  std::vector<float> gradients;
  float bias;
  float biasGradient;
  float sum;
  float blame; // aka delta
  float preactivation;
  bool dropped = false;
};

class layer {
public:
  std::vector<neuron> neurons;

  void reset() {
    for (int i = 0; i < neurons.size(); i++) {
      neurons[i].sum = 0.0f;
      neurons[i].blame = 0.0f;
      neurons[i].preactivation = 0.0f;
      neurons[i].biasGradient = 0.0f;
      neurons[i].gradients.clear();
      neurons[i].dropped = false;
    }
  }

  int size() { return neurons.size(); }
};
