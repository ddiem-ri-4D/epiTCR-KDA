"""Report which TCR and epitope sequences still lack dihedral-angle files.

Reads a dataset, collects every unique CDR3b and epitope sequence, and compares
them against the .tsv files in the dihedral-angle directory. Sequences without a
file are written to a FASTA file, ready to be folded with OmegaFold.

Run from the repository root:
    python3 utils/check_missing_structures.py --input datasets/model_data/train_test/train.parquet
"""

import os
import sys
from argparse import ArgumentParser

import pandas as pd


def find_missing_sequences(sequences, directory):
    """Return the sequences that have no <sequence>.tsv file in *directory*."""
    available = {
        os.path.splitext(name)[0]
        for name in os.listdir(directory)
        if name.endswith(".tsv")
    }
    return [sequence for sequence in sequences if sequence not in available]


def parse_args(argv=None):
    parser = ArgumentParser(
        description="List sequences that still need a 3D structure."
    )
    parser.add_argument(
        "-i", "--input", required=True,
        help="Dataset with CDR3b and epitope columns (.parquet or .csv)",
    )
    parser.add_argument(
        "-d", "--angledir", default="./datasets/dihedral_angles",
        help="Directory holding the dihedral-angle .tsv files",
    )
    parser.add_argument(
        "-o", "--outfile", default="./sequences_to_fold.fasta",
        help="FASTA file to write the missing sequences to",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if not os.path.isdir(args.angledir):
        sys.exit(f"Dihedral-angle directory does not exist: {args.angledir}")

    if args.input.endswith(".parquet"):
        data = pd.read_parquet(args.input)
    else:
        data = pd.read_csv(args.input)

    missing_columns = {"CDR3b", "epitope"} - set(data.columns)
    if missing_columns:
        sys.exit(f"Input file is missing column(s): {', '.join(sorted(missing_columns))}")

    sequences = pd.unique(pd.concat([data["CDR3b"], data["epitope"]]).dropna())
    missing = find_missing_sequences(sequences, args.angledir)

    print(f"Unique sequences in input : {len(sequences)}")
    print(f"Missing dihedral angles   : {len(missing)}")

    if not missing:
        print("All sequences already have dihedral angles; nothing to fold.")
        return 0

    with open(args.outfile, "w") as handle:
        for sequence in missing:
            handle.write(f">{sequence}\n{sequence}\n")

    print(f"Wrote {len(missing)} sequence(s) to {args.outfile}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
