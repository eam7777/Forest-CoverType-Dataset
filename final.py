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
    test_loss = reuse.BCE(d["Y_test"], test_output)
    print(f"Task 1 base model: best epoch {best_baseline}, test loss {test_loss:.4f}, test accuracy {test_accuracy:.4f}")
    reuse.plot_confusion(d["y_test"], np.argmax(test_output, axis=1), d["class_names"], "baseline")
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
        "Only weight decay":(0.0, 1e-4),
        "Only dropout": (0.1, 0.0),
        "neither":(0.0, 0.0)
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
                test_loss = reuse.BCE(d["Y_test"], test_output)
                print(f"Task 2 deep model: best epoch {best_epoch}, test loss {test_loss:.4f}, test accuracy {test_accuracies[-1]:.4f}")
                reuse.plot_confusion(d["y_test"], np.argmax(test_output, axis=1), d["class_names"], "deep")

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


    # Hyper-parameter variations, one change at a time from the main settings (my student ID seed)
    print("\nHyper-parameter variations:")
    variations = [
        # (name, layers, activation, dropout, weight decay, learning rate)
        ("baseline, learn 0.01", [10,2,5], "tanh", 0.0, 0.0, 0.01),
        ("baseline, learn 0.05", [10,2,5], "tanh", 0.0, 0.0, 0.05),
        ("baseline, learn 0.2",  [10,2,5], "tanh", 0.0, 0.0, 0.2),
        ("baseline, relu",    [10,2,5],         "relu",    0.0, 0.0,  0.05), # Swaps tanh -> ReLU
        ("baseline, sigmoid", [10,2,5],         "sigmoid", 0.0, 0.0,  0.05), # Swaps tanh -> Sigmoid
        ("deep, learn 0.01", [10,64,64,64,5], "relu", 0.1, 1e-4, 0.01),
        ("deep, learn 0.05", [10,64,64,64,5], "relu", 0.1, 1e-4, 0.05),
        ("deep, learn 0.2",  [10,64,64,64,5], "relu", 0.1, 1e-4, 0.2),
        ("deep, 32-32-32",   [10,32,32,32,5],    "relu", 0.1, 1e-4, 0.05),
        ("deep, 64-32-16",   [10,64,32,16,5],    "relu", 0.1, 1e-4, 0.05),
        ("deep, 128-64-32",  [10,128,64,32,5],   "relu", 0.1, 1e-4, 0.05),
        ("deep, 128-128-128",[10,128,128,128,5], "relu", 0.1, 1e-4, 0.05),
        ("deep, tanh",        [10,64,64,64,5],  "tanh",    0.1, 1e-4, 0.05), # Swaps ReLU -> tanh
        ("deep, sigmoid",     [10,64,64,64,5],  "sigmoid", 0.1, 1e-4, 0.05), # Swaps ReLU -> Sigmoid
    ]
    rows = []
    for name, layers, activation, dropout, weight_decay, learning_rate in variations:
        model = MLP(layers, activation, dropout_rate=dropout, weight_decay=weight_decay)
        history, best_epoch = model.train(d, n_epochs=1000, batch_size=64, learning_rate=learning_rate)
        validation_output, unused = model.forward(d["X_val"])
        test_output, unused = model.forward(d["X_test"])
        rows.append({
            "run": name,
            "parameters": model.num_parameters(),
            "best epoch": best_epoch,
            "validation loss": round(reuse.BCE(d["Y_val"], validation_output), 4),
            "test accuracy": round(np.mean(np.argmax(test_output, axis=1) == d["y_test"]), 4),
        })
    table = pandas.DataFrame(rows)
    print("\n" + table.to_string(index=False))
    table.to_csv(os.path.join(reuse.RESULTS_DIR, "variations.csv"), index=False)