# To run tasks
import reuse
from mlp import MLP
import numpy as np

if __name__ == "__main__":
    d = reuse.data()
    print("\nBase Model:")
    baseline = MLP([10,2,5], "tanh")
    history_baseline, best_baseline = baseline.train(d, n_epochs=1000, batch_size=64)
    reuse.plot_graphs(history_baseline, "baseline")

    print("\nDeep Model:")
    deepmodel = MLP([10,64,32,16,5], "relu")
    history_deepmodel, best_deepmodel = deepmodel.train(d, n_epochs=1000, batch_size=64)
    reuse.plot_graphs(history_deepmodel, "deep")
