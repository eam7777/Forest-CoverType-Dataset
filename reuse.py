# Imports for this file

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plot
import seaborn
from sklearn.metrics import confusion_matrix


###############################
#     Reusable Constants      #
###############################

# Constants
STUDENT_ID = 39417298
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(CODE_DIR, "covtype-10.csv")
RESULTS_DIR = os.path.join(CODE_DIR, "results")

# data stuff
LABEL_COLUMN = "Cover_Type"
K_CLASSES = 5
N_FEATURES = 10
SAMPLE_SIZE_PER_K = 2500
TEST_SPLIT_RATIO = 0.2
VALIDATION_SPLIT_RATIO = 0.2
CLASS_NAMES = {
    1: "Spruce/Fir",
    2: "Lodgepole Pine",
    3: "Ponderosa Pine",
    4: "Cottonwood/Willow",
    5: "Aspen",
    6: "Douglas fir",
    7: "Krummholz",
}
LEARNING_RATE = 0.05



###############################
#     Reusable Functions      #
###############################

# DATA PROCESSING FUNCTIONS

def load_raw(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    
    # Reads dataframe, column names, and label column names 
    dataframe = pd.read_csv(path)
    #dataframe.shape is (581012, 11)

    # features removing the column for label names
    features = [column for column in dataframe.columns if column != LABEL_COLUMN]

    # IDs for all classes in dataset 
    class_ids = np.sort(dataframe[LABEL_COLUMN].unique())

    return dataframe, features, class_ids

def choose_classes(classes):
    # Random using STUDENT_ID as the seed, making the output deterministic depending on the student ID
    random_gen = np.random.default_rng(STUDENT_ID)     
    # print(random_num)
    random_classes = np.sort(random_gen.choice(classes, size=K_CLASSES, replace=False))
    return random_classes

def sampling(chosen_classes, dataframe):
    sampled = []
    # Each k class, sample SAMPLE_SIZE_PER_K samples from the filtered rows, if possible
    for k in chosen_classes:
        only_k_class = dataframe[dataframe[LABEL_COLUMN] == k]
        if len(only_k_class) < SAMPLE_SIZE_PER_K:
            raise ValueError("Sample size too large for class")
        
        sampled.append(only_k_class.sample(n=SAMPLE_SIZE_PER_K, random_state=STUDENT_ID))

    # Returning a single dataframe with all samples, and all features in tact, with no index.
    combined_samples = pd.concat(sampled).reset_index(drop=True)
    return combined_samples

def mapping(samples, random_classes):
    # Making sure the tree types can be accessed by class number, even when classes are not sequential
    class_map = {old_class: new_class for new_class, old_class in enumerate(random_classes)}
    sample_row_type = samples[LABEL_COLUMN].map(class_map).to_numpy() # accessed like sample_row_type[0] = 0 for class 0 in class_map, sample_row_type[3000] = 1 for class 1 in class_map, etc.
    names = [CLASS_NAMES[old_class] for old_class in random_classes]
    return sample_row_type, names

def splitting(X,y):
    # Splitting the samples into train, validation, and test sets
    # X_train = (8000, 10), y_train = (8000,), X_val = (2000, 10), y_val = (2000,), X_test = (2500, 10), y_test = (2500,)
    X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=TEST_SPLIT_RATIO, random_state=STUDENT_ID)
    X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=VALIDATION_SPLIT_RATIO, random_state=STUDENT_ID)
    return X_train, y_train, X_val, y_val, X_test, y_test

def standardise(a, b, c):
    # Standardising the features using StandardScaler from sklearn as per the brief, reusable for any data
    scaler = StandardScaler().fit(a)
    return scaler.transform(a), scaler.transform(b), scaler.transform(c)

def one_hot(label):
    # For the output layers, 5 outputs, with the expected output being a "one_hot" array with 1 in the expected class index, and 0 for others
    # Lab 4 stuff
    hot_row = np.eye(K_CLASSES)[label]
    return hot_row


def class_split_table(y_train, y_val, y_test, class_names):
    # convenience sake saving the stuff in a file, only needed once
    rows = []
    for k, name in enumerate(class_names):
        rows.append({
            "class": name,
            "train": int(np.sum(y_train == k)),
            "validation": int(np.sum(y_val == k)),
            "test": int(np.sum(y_test == k)),
        })
    return pd.DataFrame(rows)

# run data processing in one go
def data():
    # np.set_printoptions(precision=4, suppress=True) # so i dont have to format every print
    dataframe, features, class_ids = load_raw(DATA_PATH)
    random_classes = choose_classes(class_ids) # Pick random K of 7 classes
    samples = sampling(random_classes, dataframe) # Take 2500 rows from each class K, and put into one big dataframe samples
    y, class_names = mapping(samples, random_classes) # Map class K to index i, with name = i mapping
    X_train, y_train, X_val, y_val, X_test, y_test = splitting(samples[features].to_numpy(), y) # Split samples into train, val, test
    # print(f"Dataframe shape: {dataframe.shape}")
    # print(f"Features: {features}")
    # print(f"Cover type counts: {cover_type_count}")
    # print(f"Chosen classes: {random_classes}")
    # print(f"Class of row 1500: {names[sample_row_type[1500]]} = {sample_row_type[1500]}")
    # print("How many of each class:", np.bincount(y_train)) # result: [1615 1562 1641 1595 1587]
    # print(class_names)
    split_table = class_split_table(y_train, y_val, y_test, class_names)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    split_table.to_csv(os.path.join(RESULTS_DIR, "class_split.csv"), index=False)
    X_train, X_val, X_test = standardise(X_train, X_val, X_test)
    # print(X_train.mean(axis=0).round(6), X_train.std(axis=0).round(6))
    # print(one_hot(y_train[0]), class_names[np.argmax(one_hot(y_train[0]))]) # Doing class_names(np.argmax(one_hot(y_train[n]))) on row n of the dataframe returns the class index corresponding to class_names
    return {"X_train": X_train,"y_train": y_train,"Y_train": one_hot(y_train),"X_val": X_val,"y_val": y_val,"Y_val": one_hot(y_val),"X_test": X_test,"y_test": y_test,"Y_test": one_hot(y_test),"class_names": class_names}


# ACTIVATION FUNCTIONS, using sigmoid at output layer for both models, then tanh at hidden layers for baseline model, and relu at hidden layers for deep model

def sigmoid(x): # 1/(1 + e^-x)
    x = np.clip(x, -500, 500) # Kept getting runtime errors when overfitting occured
    return 1 / (1 + np.exp(-x))

def sigmoid_slope(x): # sigmoid(x) * (1 - sigmoid(x))
    d = sigmoid(x)
    return d * (1 - d)

def relu(x): # bigger value out of 0 and x
    return np.maximum(0, x)

def relu_slope(x): # slope of relu, 1 if x>0 else 0
    return np.where(x>0, 1.0, 0.0) #Fastest one by a little bit
    # return (x>0).astype(float) # Also works but abit slower

def tanh(x): # (e^x - e^-x)/(e^x + e^-x)
    return np.tanh(x)

def tanh_slope(x): # 1 - tanh(x)^2
    return 1 - np.tanh(x)**2


# LOSS FUNCTIONS, using BCE at output layer

def BCE(y_true, y_pred): # only actually used to see the average loss
    # Kind of is used in training for the patience and early stopping thingy
    # BCE = -1/n * sum(y_true * log(y_pred) + (1 - y_true) * log(1 - y_pred))
    e = 1e-12 
    y_pred = np.clip(y_pred, e, 1 - e)
    bce_node = -(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)) # natural log np.log()
    bce = np.mean(np.sum(bce_node, axis=1)) 
    return bce

def error_signal(y_true, y_pred): # BCE derivative used with sigmoid as activation function, used for training
    # error signal = y_true - y_pred
    n = y_true.shape[0] # number of samples in the batch
    return (y_true - y_pred) / n # returns an array of error signals for each output node for each sample


# INITIALISATION FUNCTIONS, only need Glorot and He, since no SELU is used for LeCun. m = input, n = output

def glorot(m,n,rng):
    variance = 2/(m+n)
    return rng.normal(0.0, np.sqrt(variance), size=(m, n))

def he(m,n,rng):
    variance = 2/m
    return rng.normal(0.0, np.sqrt(variance), size=(m,n))

def initialise_weight(m,n,rng, what_activation, is_output):
    if not is_output and what_activation=="relu":
        return he(m,n,rng)
    else:
        return glorot(m,n,rng)

    
# GRAPHING FUNCTIONS, takes history from MLP class and plots graphs

def plot_graphs(history, model, best_epoch):
    epochs = range(1, len(history["train_loss"]) + 1) # Just how many epochs there are starting at 1
    best = best_epoch - 1 # position of the best epoch in the history lists (lists start at 0)
    figure, (loss_axis, accuracy_axis) = plot.subplots(1, 2, figsize=(11, 4))

    # LOSS graph
    loss_axis.plot(epochs, history["train_loss"], label="training")
    loss_axis.plot(epochs, history["validation_loss"], label="validation")
    loss_axis.axvline(best_epoch, color="grey", linestyle="--", label=f"best epoch ({best_epoch})") # dashed line at the best epoch
    loss_axis.scatter(best_epoch, history["validation_loss"][best], color="black", zorder=3) # dot on the validation curve (zorder puts it on top)
    loss_axis.text(0.97, 0.60, f"at epoch {best_epoch}:\ntraining {history['train_loss'][best]:.4f}\nvalidation {history['validation_loss'][best]:.4f}",
                   transform=loss_axis.transAxes, ha="right", va="top", bbox=dict(boxstyle="round", facecolor="white", alpha=0.9))
    loss_axis.set_title(f"{model}: loss")
    loss_axis.set_xlabel("epoch")
    loss_axis.set_ylabel("BCE loss")
    loss_axis.legend(loc="upper right")

    # ACCURACY graph
    accuracy_axis.plot(epochs, history["train_accuracy"], label="training")
    accuracy_axis.plot(epochs, history["validation_accuracy"], label="validation")
    accuracy_axis.axvline(best_epoch, color="grey", linestyle="--", label=f"best epoch ({best_epoch})")
    accuracy_axis.scatter(best_epoch, history["validation_accuracy"][best], color="black", zorder=3)
    accuracy_axis.text(0.97, 0.05, f"at epoch {best_epoch}:\ntraining {history['train_accuracy'][best]:.4f}\nvalidation {history['validation_accuracy'][best]:.4f}",
                       transform=accuracy_axis.transAxes, ha="right", va="bottom", bbox=dict(boxstyle="round", facecolor="white", alpha=0.9))
    accuracy_axis.set_title(f"{model}: accuracy")
    accuracy_axis.set_xlabel("epoch")
    accuracy_axis.set_ylabel("accuracy")
    accuracy_axis.legend(loc="center right")

    figure.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"{model}_curves.png")
    figure.savefig(path, dpi=150)
    plot.close(figure)
    # print(f"saved {path}")

def plot_confusion(y_true, y_pred, class_names, model):
    # rows = real, columns = model guess
    matrix = confusion_matrix(y_true, y_pred)
    figure, axis = plot.subplots(figsize=(6.5, 5.5))
    seaborn.heatmap(matrix, annot=True, fmt="d", cmap="YlOrRd", xticklabels=class_names, yticklabels=class_names, ax=axis)
    axis.set_xlabel("predicted class")
    axis.set_ylabel("true class")
    axis.set_title(f"{model}: confusion matrix (test set)")
    figure.tight_layout()
    figure.savefig(os.path.join(RESULTS_DIR, f"{model}_confusion.png"), dpi=150)
    plot.close(figure)

# Testing print functions :)
# def tester():
#     np.set_printoptions(precision=4, suppress=True) # so i dont have to format every print
    # z = np.array([[1.0, 2.0, 3.0]])
    # print(BCE(np.array([[0, 0, 1]]), sigmoid(z)))      # 3.4888...
    # print(BCE(np.eye(5)[[0, 3]], np.full((2, 5), 0.5)))  # 3.4657... (5 x ln 2)
    # print(error_signal(np.array([[0, 0, 0, 1, 0]]), np.array([[0.1, 0.2, 0.05, 0.7, 0.3]])))
    # rng = np.random.default_rng(STUDENT_ID)

    # pass


# if __name__ == "__main__":
#     d = data()
#     tester()
