r"""Predict TCR-peptide binding with a trained epiTCR-KDA model.

Run from the repository root, for example:
    python3 test.py \
        --testfile    datasets/model_data/train_test/test.parquet \
        --savedmodel  models/KDA_model.h5 \
        --outfile     datasets/predictions/test_prediction.parquet
"""

import pandas as pd
import warnings
import sys
from keras.models import load_model
from argparse import ArgumentParser
import modules.processor as processor

warnings.filterwarnings('ignore')

def main():
    # Argument parsing
    parser = ArgumentParser(description="Predict binding with a trained epiTCR-KDA model.")
    parser.add_argument("-te", "--testfile", required=True,
                        help="Test set (.parquet) with CDR3b and epitope columns")
    parser.add_argument("-sm", "--savedmodel", required=True,
                        help="Trained model to load (.h5)")
    parser.add_argument("-o", "--outfile", required=True,
                        help="Path to write the predictions to (.parquet)")

    args = parser.parse_args()

    # Load and process the dataset
    print("###---LOADING DATA")
    test_data = pd.read_parquet(args.testfile)
    test_data = processor.validate_tcr_length(test_data)
    test_data = processor.validate_epitope_length(test_data)
    test_data = test_data.reset_index(drop=True)

    print("###---DATA REPRESENTATION")
    X_test = processor.data_representation(test_data)
    X_test_cv = processor.prepare_cv_data(X_test)

    # Load the pre-trained model
    print("###---LOAD MODEL PRETRAINING")
    loaded_model = load_model(args.savedmodel)

    # Evaluation
    print("###---EVALUATION")
    predicted_probabilities = loaded_model.predict(X_test_cv)
    predicted_labels = (predicted_probabilities >= 0.5).astype(int)

    results_df = pd.DataFrame({
        'proba_pred': predicted_probabilities.squeeze(),
        'binder_pred': predicted_labels.squeeze()
    })
    predicted_data = pd.concat([test_data, results_df], axis=1)

    # Save the predictions
    print("###---SAVE DATA")
    predicted_data.to_parquet(args.outfile)

    return 0

if __name__ == "__main__":
    sys.exit(main())
