r"""k-nearest neighbours baseline for TCR-peptide binding prediction.

Run from the repository root:
    python3 -m modules.modeling.knn \
        --trainfile datasets/model_data/train_test/train.parquet \
        --testfile  datasets/model_data/train_test/test.parquet \
        --savemodel knn_model.pickle \
        --outfile   knn_prediction.parquet
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from argparse import ArgumentParser
import modules.processor as processor
import warnings
import sys
import pickle

warnings.filterwarnings('ignore')

def main():
    # Argument parsing
    parser = ArgumentParser(description="k-nearest neighbours baseline for TCR-peptide binding prediction.")
    parser.add_argument("-tr", "--trainfile", required=True,
                        help="Training set (.parquet) with CDR3b, epitope and binder columns")
    parser.add_argument("-te", "--testfile", required=True,
                        help="Test set (.parquet) with CDR3b, epitope and binder columns")
    parser.add_argument("-sm", "--savemodel", required=True,
                        help="Path to write the trained model to (.pickle)")
    parser.add_argument("-o", "--outfile", required=True,
                        help="Path to write the test-set predictions to (.parquet)")

    args = parser.parse_args()

    print("###---LOADING DATA")

    train_data = pd.read_parquet(args.trainfile)
    test_data = pd.read_parquet(args.testfile)
    train_data = train_data.reset_index(drop=True)
    test_data = test_data.reset_index(drop=True)

    train_data = train_data[["CDR3b", "epitope", "binder"]]
    test_data = test_data[["CDR3b", "epitope", "binder"]]

    print("###---DATA REPRESENTATION")

    tcr_epitope_split = processor.data_representation(train_data)
    full_train_data = pd.concat([train_data, tcr_epitope_split], axis=1)
    X_train, y_train = processor.downsample_data(full_train_data)

    X_test, y_test = processor.data_representation(test_data), test_data[["binder"]]

    X_train_cv, y_train_cv = processor.prepare_cv_data(X_train), np.squeeze(np.array(y_train))
    X_test_cv, y_test_cv = processor.prepare_cv_data(X_test), np.squeeze(np.array(y_test))

    print("###---TRAINING")

    knn_model = KNeighborsClassifier(n_neighbors=5)
    knn_model.fit(X_train_cv.reshape(len(X_train_cv), -1), y_train_cv)

    knn_predictions = knn_model.predict(X_test_cv.reshape(len(X_test_cv), -1))
    knn_accuracy = accuracy_score(y_test_cv, knn_predictions)
    knn_auc = roc_auc_score(y_test_cv, knn_model.predict_proba(X_test_cv.reshape(len(X_test_cv), -1))[:, 1])

    print(f"KNN Accuracy: {knn_accuracy}")
    print(f"KNN AUC: {knn_auc}")

    with open(args.savemodel, 'wb') as f:
        pickle.dump(knn_model, f)

    print("###---EVALUATION-TEST")

    predicted_probabilities = knn_model.predict_proba(X_test_cv.reshape(len(X_test_cv), -1))[:, 1]
    predicted_labels = (predicted_probabilities >= 0.5).astype(int)

    df_label = pd.DataFrame({
        'proba_pred': predicted_probabilities,
        'binder_pred': predicted_labels
    })
    data_pred = pd.concat([test_data, df_label], axis=1)

    print("###---SAVE DATA TEST")
    data_pred.to_parquet(args.outfile)

    return 0

if __name__ == "__main__":
    sys.exit(main())
