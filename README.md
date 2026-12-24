# epiTCR-KDA: Knowledge Distillation model on Dihedral Angles for TCR-peptide prediction


This repository contains code and data to train [epiTCR-KDA](https://academic.oup.com/bioinformaticsadvances/advance-article/doi/10.1093/bioadv/vbae190/7914039) model.

## Requirements

The pinned environment is defined in `environment.yml` (Python 3.6.8,
TensorFlow and Keras 2.6.0). Create it with conda:

```bash
conda env create -f environment.yml
conda activate kda
```

## How to run epiTCR-KDA

![pipeline](assets/Figure1_cut.png)

All commands below are run from the repository root.

### 1. Clone the repository

```bash
git clone https://github.com/ddiem-ri-4D/epiTCR-KDA
cd epiTCR-KDA
conda env create -f environment.yml
conda activate kda
```

### 2. Prepare the data

The repository ships a small example of every input. The full sets are hosted
separately:

| Directory | Contents | Full set |
| --- | --- | --- |
| `datasets/model_data/` | training, test and the 18 held-out test sets | included |
| `datasets/structures_pdb/` | predicted 3D structures, one `.pdb` per sequence | [figshare](https://figshare.com/s/5a3108ca4ac0d2619557) |
| `datasets/dihedral_angles/` | dihedral angles, one `.tsv` per sequence | [figshare](https://figshare.com/s/7f2c7f0b67f6ba41cb00) |

Unpack each archive into its own directory, alongside the examples already
there.

### 3. Check which sequences still need a structure

The model reads one dihedral-angle file per sequence, so every CDR3b and
epitope in your data needs a `.tsv` in `datasets/dihedral_angles/`. List the
ones that are missing:

```bash
python3 utils/check_missing_structures.py \
        --input datasets/model_data/train_test/train.parquet
```

The missing sequences are written to `sequences_to_fold.fasta`. If there are
none, go to step 4. Otherwise fold them first:

#### 3.1 Run OmegaFold

Pass `sequences_to_fold.fasta` to [OmegaFold](https://github.com/HeliXonProtein/OmegaFold)
(`datasets/omegafold_input/example_input.fasta` shows the expected format) and
put the resulting `.pdb` files into `datasets/structures_pdb/`.

#### 3.2 Extract the dihedral angles

Convert the structures to dihedral angles with
[Biopython](https://biopython.org/docs/dev/api/Bio.PDB.internal_coords.html).
The script reads every `.pdb` in `datasets/structures_pdb/` and writes one
`.tsv` per sequence into `datasets/dihedral_angles/`:

```bash
python3 utils/pdb_to_dihedral_angles.py
```

Re-run step 3 to confirm nothing is left, then continue.

### 4. Train and predict

Both scripts take a `.parquet` file with a `CDR3b` column, an `epitope` column
and, for training, a `binder` column:

| CDR3b         | epitope       | binder|
| ------------- |:-------------:| -----:|
| AASSYGQNFV    | QIKVRVDMV     | 1     |
| AIRAGGDEQ     | HSKKKCDEL     | 1     |
| AISETDKLG     | LPPIVAKEI     | 1     |
| SARDRVRTDTQY  | FVSKLYYFE     | 0     |
| SARDRVRTDTQY  | KLSHQPVLL     | 0     |

Train a model and write its predictions for the test set:

```bash
python3 train.py \
        --trainfile datasets/model_data/train_test/train.parquet \
        --testfile  datasets/model_data/train_test/test.parquet \
        --savemodel models/KDA_model.h5 \
        --outfile   datasets/predictions/test_prediction.parquet
```

Predict with a model that is already trained:

```bash
python3 test.py \
        --testfile   datasets/model_data/train_test/test.parquet \
        --savedmodel models/KDA_model.h5 \
        --outfile    datasets/predictions/test_prediction.parquet
```

Two columns are added to the input: `proba_pred`, the predicted probability of
binding, and `binder_pred`, that probability thresholded at 0.5.

`models/KDA_model.h5` is the trained model released with the paper. Training
writes to whatever `--savemodel` names, so give it a different path to keep the
released model.

What gets saved is the distilled student: `distiller.fit()` trains that network
in place, and `train.py` saves it. The script also trains an identical student
without distillation, as a baseline for comparison; that one is never saved.

### 5. Baseline models

`modules/modeling/` holds the architectures epiTCR-KDA was compared against
(CNN, DNN, MLP, LSTM, BiLSTM, Transformer, random forest, XGBoost, SVM, kNN,
logistic regression and naive Bayes). `teacher_student_kd.py` repeats what
`train.py` does and is kept for reference. Each takes
the same arguments as `train.py` and is run as a module from the repository
root:

```bash
python3 -m modules.modeling.cnn \
        --trainfile datasets/model_data/train_test/train.parquet \
        --testfile  datasets/model_data/train_test/test.parquet \
        --savemodel cnn_model.h5 \
        --outfile   cnn_prediction.parquet
```

## Repository structure

```
epiTCR-KDA/
├── train.py                 Train the model and predict on a test set
├── test.py                  Predict with an already trained model
├── environment.yml          Conda environment
├── models/                  Trained model released with the paper
├── modules/
│   ├── architectures.py     The Distiller (knowledge-distillation) model
│   ├── processor.py         Encoding, filtering and downsampling
│   ├── model.py             Evaluation and plotting helpers
│   └── modeling/            Baseline architectures for comparison
├── utils/
│   ├── check_missing_structures.py  List sequences without dihedral angles
│   └── pdb_to_dihedral_angles.py    Convert .pdb structures to .tsv angles
├── datasets/
│   ├── model_data/          Training, test and held-out test sets
│   ├── structures_pdb/      Predicted 3D structures (.pdb)
│   ├── dihedral_angles/     Dihedral angles per sequence (.tsv)
│   ├── omegafold_input/     Example FASTA for OmegaFold
│   └── predictions/         Where predictions are written
└── assets/                  Figures from the paper
```

## License

This project is released under the Creative Commons
Attribution-NonCommercial 4.0 International license. See [LICENSE](LICENSE).

## Contact
For more questions or feedback, please post an [Issue](https://github.com/ddiem-ri-4D/epiTCR-KDA/issues/new).

## Citation
Please cite this paper if it helps your research:
```bibtex
@article{10.1093/bioadv/vbae190,
    author = {Pham, My-Diem Nguyen and Su, Chinh Tran-To and Nguyen, Thanh-Nhan and Nguyen, Hoai-Nghia and Nguyen, Dinh Duy An and Giang, Hoa and Nguyen, Dinh-Thuc and Phan, Minh-Duy and Nguyen, Vy},
    title = {epiTCR-KDA: Knowledge Distillation model on Dihedral Angles for TCR-peptide prediction},
    journal = {Bioinformatics Advances},
    pages = {vbae190},
    year = {2024},
    month = {11},
    issn = {2635-0041},
    doi = {10.1093/bioadv/vbae190},
    url = {https://doi.org/10.1093/bioadv/vbae190},
    eprint = {https://academic.oup.com/bioinformaticsadvances/advance-article-pdf/doi/10.1093/bioadv/vbae190/60923941/vbae190.pdf},
}
```
## Reference

My-Diem Nguyen Pham, Thanh-Nhan Nguyen, Le Son Tran, Que-Tran Bui Nguyen, Thien-Phuc Hoang Nguyen, Thi Mong Quynh Pham, Hoai-Nghia Nguyen, Hoa Giang, Minh-Duy Phan, Vy Nguyen, epiTCR: a highly sensitive predictor for TCR–peptide binding, Bioinformatics, Volume 39, Issue 5, May 2023, btad284, https://doi.org/10.1093/bioinformatics/btad284
