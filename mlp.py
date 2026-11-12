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
    pass





#Testing

if __name__ == "__main__":
    f, slope = get_activation("tanh")
    print(f(np.array([0.0, 1.0])), slope(np.array([0.0])))   # [0.     0.7616] [1.]
    get_activation("Error testing")