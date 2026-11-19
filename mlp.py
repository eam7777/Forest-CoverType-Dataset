# Baseline model using Multi Layer Perceptron

import numpy as np
import reuse

ACTIVATIONS = {
    "relu": (reuse.relu, reuse.relu_slope),
    "tanh": (reuse.tanh, reuse.tanh_slope),
    "sigmoid": (reuse.sigmoid, reuse.sigmoid_slope)
}

def get_activation(name):
    if name not in ACTIVATIONS:
        raise ValueError(f"Unknown activation")
    return ACTIVATIONS[name]


class MLP:
    # Default activation is ReLU in all hidden layers, only the 
    def __init__(self, layers, activation, random_gen=reuse.STUDENT_ID, dropout_rate = 0, weight_decay=0):
        self.layer_sizes = layers
        self.dropout_rate = dropout_rate
        self.weight_decay = weight_decay
        self.activation, self.activation_slope = get_activation(activation)
        self.rng = np.random.default_rng(random_gen)

        #weights and biases in a 2d array showing
        self.weights = []
        self.biases = []
        tables = len(layers) - 1
        for i, (m,n) in enumerate(zip(layers[:-1],layers[1:])): # Starting at hidden layer's 1 and 2, so on, finding m inputs, and n outputs
            is_output = (i == tables-1) # check if we at the output layer for initialising next weights
            self.weights.append(reuse.initialise_weight(m,n,self.rng,activation,is_output)) # random weights using the activation func 
            self.biases.append(np.zeros(n)) # all biases 0 at start

    def num_parameters(self):
        total = 0
        for w in self.weights:
            total += w.size
        for b in self.biases:
            total += b.size
        return total

    def forward(self,X, training=False): # Takes the input X, runs the weighted sum and activation function, then returns
        v_output = [X] # a table of values, starting at the input variables
        w_sums = []
        masks = []
        n_layers = len(self.layer_sizes) - 1
        for layer in range(n_layers):
            v_input = v_output[-1] # data from previous entry (layer=0, will just be X, layer=1 will be hidden layer 1's outputs)
            total = (v_input @ self.weights[layer]) + self.biases[layer] # big matrix multiplication with biases

            if layer == n_layers - 1: # Output layer
                output = reuse.sigmoid(total)
            else: # not output layer
                output = self.activation(total)
                keep = 1-self.dropout_rate
                if training and self.dropout_rate>0: # DROPOUT: uses binomial distribution to create a mask, which when multiplies turns off nodes at random, or scales them up to compensate
                    mask = self.rng.binomial(1, keep, size=output.shape) / keep
                else:
                    mask = np.ones(output.shape)
                output = output*mask
                masks.append(mask)

            w_sums.append(total) # stores each layers nodes weighted sums
            v_output.append(output) # stores each layers nodes output values

        stored = {"V":v_output,"Z":w_sums,"M": masks}
        return output, stored # Output is used only for when calculating loss/validation, stored is only used for training

    def backward(self, stored, Y):
        v_output = stored["V"]
        w_sums = stored["Z"]
        n_layers = len(self.layer_sizes) - 1
        gradient_w = [None] * n_layers
        gradient_b = [None] * n_layers
        error_signal = reuse.error_signal(Y, v_output[-1]) # Finding error of the output layer v_output[-1]
        masks = stored["M"]

        for layer in range(n_layers-1, -1, -1): # going backward
            v_input = v_output[layer]

            # Time to find out the gradient of the descent for the weights, and the biases to be updated
            gradient_w[layer] = -(v_input.T @ error_signal) # .T "transpose" just rotates a table so cols = rows, rows = cols. 
            gradient_b[layer] = -np.sum(error_signal, axis=0)

            # Looping time
            if layer>0:
                blame = error_signal @ self.weights[layer].T
                error_signal = blame * self.activation_slope(w_sums[layer - 1]) * masks[layer-1]

        return gradient_w, gradient_b

    def update(self, gradient_w, gradient_b, learning_rate):
        for layer in range(len(self.layer_sizes) - 1):
            self.weights[layer] -= learning_rate * ((gradient_w[layer] + self.weight_decay) * self.weights[layer]) # Weight decay added (new weight = old weight - learning rate * (gradient + lambda * old weight))
            self.biases[layer] -= learning_rate * gradient_b[layer]

    def step(self, X, Y, learning_rate):
        unused, stored = self.forward(X, training=True)
        gradient_w, gradient_b = self.backward(stored, Y)
        self.update(gradient_w, gradient_b, learning_rate)

    def train(self, d, n_epochs, batch_size, learning_rate=reuse.LEARNING_RATE, patience=20):
        rng = np.random.default_rng(reuse.STUDENT_ID)
        history = {"train_loss": [], "validation_loss": [],"train_accuracy":[], "validation_accuracy": []}
        
        # Early stopping vars
        best_validation_loss = np.inf
        best_epoch = 0
        best_weights = None
        best_biases = None
        epochs_without_improvement = 0
        e = 1e-6

        for epoch in range(1, n_epochs+1):
            order = rng.permutation(len(d["X_train"]))
            for start in range(0, len(d["X_train"]), batch_size):
                end = start + batch_size
                rows = order[start:end]
                self.step(d["X_train"][rows], d["Y_train"][rows], learning_rate)

            # Getting validation and loss
            train_output, unused = self.forward(d["X_train"])
            validation_output, unused = self.forward(d["X_val"])
            train_loss = reuse.BCE(d["Y_train"], train_output)
            train_accuracy = np.mean(np.argmax(train_output, axis=1) == d["y_train"])
            validation_loss = reuse.BCE(d["Y_val"], validation_output)
            validation_accuracy = np.mean(np.argmax(validation_output, axis=1) == d["y_val"])

            #Using the epoch as the index anyways (well minus 1 cuz it looks nicer when printed), record the history of training loss, validation loss, and validation accuracy
            history["train_loss"].append(train_loss)
            history["validation_loss"].append(validation_loss)
            history["train_accuracy"].append(train_accuracy)
            history["validation_accuracy"].append(validation_accuracy)

            # Test print
            #print(f"epoch {epoch}: train loss {train_loss:.4f}, validation loss {validation_loss:.4f}, "f"validation accuracy {validation_accuracy:.3f}")

            # Early stopping stuff
            if validation_loss < best_validation_loss - e:
                best_validation_loss = validation_loss
                best_epoch = epoch
                best_weights = [w.copy() for w in self.weights]
                best_biases = [b.copy() for b in self.biases]
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    
                    break

        # Go back to best weights and biases and return
        print(f"Best epoch: {best_epoch}")
        self.weights = best_weights
        self.biases = best_biases 
        return history, best_epoch


#Testing

if __name__ == "__main__":
    # np.set_printoptions(precision=4, suppress=True)

    # f, slope = get_activation("tanh")
    # print(f(np.array([0.0, 1.0])), slope(np.array([0.0])))

    np.set_printoptions(precision=4, suppress=True) # so i dont have to format every print

    # steps to running it:
    # 1. reuse.data() 
    # 2. initialise: var = mlp([<node count per layer>],"relu")
    # 3. do the training as shown

    # setup
    # deep = mlp([10, 64, 32, 16, 5], "relu")
    #print("weight shapes:", [w.shape for w in deep.weights])
    #print("parameters:", deep.num_parameters())

    # Initial test (unneeded for it to work)
    # output, unused = deep.forward(d["X_val"])
    # print(f"before training: val loss {reuse.BCE(d["Y_val"], output):.4f}, "
    #       f"validation accuracy {np.mean(np.argmax(output, axis=1) == d["y_val"]):.3f}")

    # training
    # d = reuse.data()
    # rng = np.random.default_rng(reuse.STUDENT_ID)
    # batch_size = 64 # Done in batches of size n, if it cuts off at end python just does a smaller batch
    # n_epochs = 50
    # for epoch in range(1, n_epochs + 1):
    #     order = rng.permutation(len(d["X_train"]))
    #     for start in range(0, len(d["X_train"]), batch_size):
    #         end = start + batch_size
    #         rows = order[start:end]
    #         deep.step(d["X_train"][rows], d["Y_train"][rows])

    #     # Getting validation and loss
    #     output, unused = deep.forward(d["X_val"])
    #     print(f"epoch {epoch}: val loss {reuse.BCE(d["Y_val"], output):.4f}, "f"validation accuracy {np.mean(np.argmax(output, axis=1) == d["y_val"]):.3f}")
