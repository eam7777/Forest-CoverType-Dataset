# To run tasks
import reuse
from mlp import MLP

if __name__ == "__main__":
    d = reuse.data()
    print("\nBase Model:")
    baseline = MLP([10,2,5], "tanh")
    history_baseline = baseline.train(d, n_epochs=10, batch_size=64)

    print("\nDeep Model:")
    deepmodel = MLP([10,64,32,16,5], "relu")
    history_deepmodel = deepmodel.train(d, n_epochs=10, batch_size=64)