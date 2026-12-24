r"""Multi-layer perceptron baseline for TCR-peptide binding prediction.

Run from the repository root:
    python3 -m modules.modeling.mlp \
        --trainfile datasets/model_data/train_test/train.parquet \
        --testfile  datasets/model_data/train_test/test.parquet \
        --savemodel mlp_model.h5 \
        --outfile   mlp_prediction.parquet
"""

import numpy as np
import pandas as pd
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import roc_auc_score
from argparse import ArgumentParser
import modules.processor as processor
import warnings
import sys

warnings.filterwarnings('ignore')

def main():
    # Argument parsing
    parser = ArgumentParser(description="Multi-layer perceptron baseline for TCR-peptide binding prediction.")
    parser.add_argument("-tr", "--trainfile", required=True,
                        help="Training set (.parquet) with CDR3b, epitope and binder columns")
    parser.add_argument("-te", "--testfile", required=True,
                        help="Test set (.parquet) with CDR3b, epitope and binder columns")
    parser.add_argument("-sm", "--savemodel", required=True,
                        help="Path to write the trained model to (.h5)")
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

    mlp_model = keras.Sequential([
        keras.Input(shape=(17 * 4,)),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(1, activation="sigmoid"),
    ])

    mlp_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    mlp_model.fit(X_train_cv.reshape(len(X_train_cv), -1), y_train_cv, epochs=10, batch_size=64, validation_split=0.2)

    mlp_loss, mlp_accuracy = mlp_model.evaluate(X_test_cv.reshape(len(X_test_cv), -1), y_test_cv)
    mlp_auc = roc_auc_score(y_test_cv, mlp_model.predict(X_test_cv.reshape(len(X_test_cv), -1)))

    print(f"MLP Accuracy: {mlp_accuracy}")
    print(f"MLP AUC: {mlp_auc}")

    mlp_model.save(args.savemodel)

    print("###---EVALUATION-TEST")

    predicted_probabilities = mlp_model.predict(X_test_cv.reshape(len(X_test_cv), -1))
    predicted_labels = (predicted_probabilities >= 0.5).astype(int)

    df_label = pd.DataFrame({
        'proba_pred': predicted_probabilities.squeeze(),
        'binder_pred': predicted_labels.squeeze()
    })
    data_pred = pd.concat([test_data, df_label], axis=1)

    print("###---SAVE DATA TEST")
    data_pred.to_parquet(args.outfile)

    return 0

if __name__ == "__main__":
    sys.exit(main())
