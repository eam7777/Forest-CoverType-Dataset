# Baseline model using Multi Layer Perceptron

import numpy as np
import reuse

ACTIVATIONS = {
    "relu": (reuse.relu, reuse.relu_slope),
    "tanh": (reuse.tanh, reuse.tanh_slope),
    "sigmoid": (reuse.sigmoid, reuse.sigmoid_slope)
}

def get_activation(name):
    # Working with the activation functions in reuse.py, pull both at once
    try:
        return ACTIVATIONS[name]
    except KeyError:
        print(f"Key Error caught: no known activation function called: {name}")


class mlp:
    # Default activation is ReLU in all hidden layers, only the 
    def __init__(self, layers, activation):
        self.layer_sizes = layers
        self.activation, self.activation_slope = reuse.get_activation(activation)
        self.rng = np.random.default_rng(reuse.STUDENT_ID)

        #weights and biases in a 2d array showing
        self.weights = []
        self.biases = []
        tables = len(layers-1)
        for i, (m,n) in enumerate(zip(layers[:-1],layers[1:])): # Starting at layer 1 and layer 2, so on, finding m inputs, and n outputs
            is_output = (i == tables-1) # check if we at the output layer for initialising next weights
            self.weights.append(reuse.initialise_weight(m,n,self.rng,activation,is_output))
            self.biases.append(np.zeros(n))

    def num_parameters(self):
        total = 0
        for w in self.weights:
            total += w.size
        for b in self.biases:
            total += b.size
        return total





#Testing

if __name__ == "__main__":
    f, slope = get_activation("tanh")
    print(f(np.array([0.0, 1.0])), slope(np.array([0.0])))   # [0.     0.7616] [1.]
    get_activation("Error testing")