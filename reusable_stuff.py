# Imports for this file

import os
import numpy as np
import pandas as pd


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



###############################
#     Reusable Functions      #
###############################


def load_raw(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    
    # Reads dataframe, column names, and label column names 
    dataframe = pd.read_csv(path)
    #dataframe.shape is (581012, 11)