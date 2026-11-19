# To run tasks
import reuse
from mlp import MLP
import numpy as np

if __name__ == "__main__":
    d = reuse.data()

    # Train baseline
    print("\nBase Model:")
    baseline = MLP([10,2,5], "tanh", dropout_rate=0.1, weight_decay=1e-4) # drop=0.1 and wd = 1e-4 gives optimal result compared to 0.1<drop<0.5, and 1e-5<wd<1e-3
    history_baseline, best_baseline = baseline.train(d, n_epochs=1000, batch_size=64)
    reuse.plot_graphs(history_baseline, "baseline")
    # Test baseline
    test_output, unused = baseline.forward(d["X_test"])
    test_accuracy = np.mean(np.argmax(test_output, axis=1) == d["y_test"])
    print(f"test accuracy {test_accuracy:.4f}")
    


    # Training deep model
    print("\nDeep Model:")
    deepmodel = MLP([10,64,32,16,5], "relu",dropout_rate=0.1, weight_decay=1e-4) # Same drop and wd for fair comparison
    history_deepmodel, best_deepmodel = deepmodel.train(d, n_epochs=1000, batch_size=64)
    reuse.plot_graphs(history_deepmodel, "deep")
    # Test deep model
    test_output, unused = deepmodel.forward(d["X_test"])
    test_accuracy = np.mean(np.argmax(test_output, axis=1) == d["y_test"])
    print(f"test accuracy {test_accuracy:.4f}")