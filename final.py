# To run tasks
import reuse
import os
import pandas
from mlp import MLP
import numpy as np

if __name__ == "__main__":
    d = reuse.data()

    # Train baseline
    print("\nBase Model:")
    baseline = MLP([reuse.N_FEATURES,2,reuse.K_CLASSES], "tanh")
    history_baseline, best_baseline = baseline.train(d, n_epochs=1000, batch_size=64)
    reuse.plot_graphs(history_baseline, "baseline", best_baseline)
    # Test baseline
    test_output, unused = baseline.forward(d["X_test"])
    test_accuracy = np.mean(np.argmax(test_output, axis=1) == d["y_test"])
    print(f"Task 1 base model: best epoch {best_baseline}, test accuracy {test_accuracy:.4f}")
    
    # # Training deep model
    # print("\nDeep Model:")
    # deepmodel = MLP([10,64,64,64,5], "relu",dropout_rate=0.1, weight_decay=1e-4) # drop=0.1 and wd = 1e-4 gives optimal result compared to 0.1<drop<0.5, and 1e-5<wd<1e-3
    # history_deepmodel, best_deepmodel = deepmodel.train(d, n_epochs=1000, batch_size=64)
    # reuse.plot_graphs(history_deepmodel, "Deep Model - No Techniques")
    # # Test deep model
    # test_output, unused = deepmodel.forward(d["X_test"])
    # test_accuracy = np.mean(np.argmax(test_output, axis=1) == d["y_test"])
    # print(f"test accuracy {test_accuracy:.4f}")
    # print(f"Best epoch: {best_deepmodel}")

    # Deep model, running with 3 different seeds, and 4 different modes, testing the impact of weight decay and dropout
    print("\nDeep Model (testing varying weight decay and dropout):")
    seeds = [reuse.STUDENT_ID, 1, 2] # over 3 seeds

    # Name of each run and its dropout rate and weight decay
    runs = {
        "both techniques": (0.1, 1e-4),
        "no dropout":      (0.0, 1e-4),
        "no weight decay": (0.1, 0.0),
        "neither":         (0.0, 0.0)
    }
    # 2 loops, 1 for the type of test, 1 for the seed, finding averages
    summary = []
    for name in runs:
        dropout, weight_decay = runs[name]
        validation_losses = []
        test_accuracies = []
        best_epochs = []

        for seed in seeds:
            # print(f"\n{name}, seed {seed}:")
            model = MLP([reuse.N_FEATURES,64,64,64,reuse.K_CLASSES], "relu", random_gen=seed, dropout_rate=dropout, weight_decay=weight_decay)
            history, best_epoch = model.train(d, n_epochs=1000, batch_size=64)
            best_epochs.append(best_epoch)

            # saving my student ID plot for the report
            if seed == reuse.STUDENT_ID:
                reuse.plot_graphs(history, "ablation_" + name.replace(" ", "_"), best_epoch)

            # Score the finished model (it already has its best epoch's weights)
            validation_output, unused = model.forward(d["X_val"])
            test_output, unused = model.forward(d["X_test"])
            validation_losses.append(reuse.BCE(d["Y_val"], validation_output))
            test_accuracies.append(np.mean(np.argmax(test_output, axis=1) == d["y_test"]))

            if name == "both techniques" and seed==reuse.STUDENT_ID: # Task 2's main model using my student ID and both techniques (should just be the first model ran)
                print(f"Task 2 deep model: best epoch {best_epoch}, test accuracy {test_accuracies[-1]:.4f}")

        # Average and standard deviation over the 3 seeds
        summary.append({
            "run": name,
            "dropout": dropout,
            "weight decay": weight_decay,
            "validation loss mean": round(np.mean(validation_losses), 4),
            "validation loss std": round(np.std(validation_losses), 4),
            "test accuracy mean": round(np.mean(test_accuracies), 4),
            "test accuracy std": round(np.std(test_accuracies), 4),
            "mean best epoch": round(np.mean(best_epochs), 4)
        })

    # Print and save the table
    table = pandas.DataFrame(summary)
    print("\n" + table.to_string(index=False))
    table.to_csv(os.path.join(reuse.RESULTS_DIR, "ablation.csv"), index=False)