import os
import sys

# Add project root to Python path (same as train.py)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data_tools.dataset import MoleculeDatasetBuilder


def main():
    builder = MoleculeDatasetBuilder(
        repr_1="rdkit",   # representation doesn't affect dataset size
        repr_2=None,
        custom_trainval="/work/pi_annagreen_umass_edu/shiyun/MycoPermeNet-v2-pub/data/train_scaffold_split.csv",
        custom_test="/work/pi_annagreen_umass_edu/shiyun/MycoPermeNet-v2-pub/data/test_scaffold_split.csv",
    )

    train_set, test_set = builder.build()

    print("Number of training samples:", len(train_set))
    print("Number of test samples:", len(test_set))


if __name__ == "__main__":
    main()
