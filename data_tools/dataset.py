import random
from typing import List, Dict, Any, Literal, Tuple
import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import MinMaxScaler
from rdkit import Chem, DataStructs
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem import Descriptors, AllChem
import torch
from torch_geometric.datasets import MoleculeNet
from datasets import load_dataset

from unimol_tools import UniMolRepr
from transformers import AutoTokenizer, AutoModel


def get_scaffold(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(scaffold)
    else:
        return None


# From Chemprop 1.6.1
def scaffold_balanced_split(
    samples: List[Dict[str, Any]],
    val_ratio: float = 0.2,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[List[int], List[int]]:

    scaffolds = []
    valid_indices = []

    # Acyclic molecules map to an empty Bemis-Murcko scaffold (""). Grouping them
    # under that shared key creates one giant pseudo-scaffold family that gets
    # assigned as a single block (e.g. all 320 FreeSolv acyclics into validation).
    # Instead, force every empty-scaffold molecule directly into the training set;
    # they carry no scaffold, so this introduces no scaffold leakage.
    empty_scaffold_indices = []

    for i, item in enumerate(samples):
        s = get_scaffold(item["smiles"])
        if s is None:
            continue
        if s == "":
            empty_scaffold_indices.append(i)
            continue
        scaffolds.append(s)
        valid_indices.append(i)

    # projection: scaffold -> indices
    scaffold_to_indices = {}
    for real_idx, s in zip(valid_indices, scaffolds):
        scaffold_to_indices.setdefault(s, []).append(real_idx)

    scaffold_index_sets = list(scaffold_to_indices.values())
    total_sample_count = len(samples)
    val_size_target = int(val_ratio * total_sample_count)
    train_size_target = total_sample_count - val_size_target

    big_sets, small_sets = [], []
    for index_set in scaffold_index_sets:
        if len(index_set) > val_size_target // 2:
            big_sets.append(index_set)
        else:
            small_sets.append(index_set)

    rng = random.Random(seed)
    rng.shuffle(big_sets)
    rng.shuffle(small_sets)
    all_index_sets = big_sets + small_sets

    # Empty-scaffold molecules are pinned to training up front.
    train_indices = list(empty_scaffold_indices)
    val_indices = []
    for index_set in all_index_sets:
        if len(train_indices) + len(index_set) <= train_size_target:
            train_indices.extend(index_set)
        else:
            val_indices.extend(index_set)

    if verbose:
        # Map from sample index to scaffold string
        index_to_scaffold = {}
        for scaffold, indices in scaffold_to_indices.items():
            for idx in indices:
                index_to_scaffold[idx] = scaffold

        # Count distinct non-empty scaffolds in each split. Empty-scaffold
        # (acyclic) molecules were forced into training and are not keyed here,
        # so index_to_scaffold.get(idx) is None for them and is skipped.
        train_scaffolds = set(
            s for idx in train_indices
            if (s := index_to_scaffold.get(idx)) is not None
        )
        val_scaffolds = set(
            s for idx in val_indices
            if (s := index_to_scaffold.get(idx)) is not None
        )

        print(
            f"Set1 scaffold: {len(train_scaffolds)} "
            f"| Set2 scaffold: {len(val_scaffolds)}"
        )

    return train_indices, val_indices


def compute_rdkit_descriptors(smiles_list, scaler=None):
    descriptor_funcs = Descriptors._descList
    descriptor_names = [desc_name for desc_name, _ in descriptor_funcs]
    n_samples = len(smiles_list)
    rdkit_descs = np.zeros((n_samples, len(descriptor_names)))

    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            rdkit_descs[i, :] = [desc_fn(mol) for _, desc_fn in descriptor_funcs]
        else:
            rdkit_descs[i, :] = np.nan

    rdkit_df = pd.DataFrame(rdkit_descs, columns=descriptor_names)

    # Convert inf/-inf to NaN, then impute
    rdkit_df = rdkit_df.replace([np.inf, -np.inf], np.nan)

    # If an entire descriptor column is NaN, drop it or fill with 0.
    # Filling with 0 is easiest because it preserves descriptor dimension.
    rdkit_df = rdkit_df.fillna(rdkit_df.mean())
    rdkit_df = rdkit_df.fillna(0.0)

    # Extra safety: clip absurdly large values before scaling
    rdkit_df = rdkit_df.clip(lower=-1e12, upper=1e12)

    # Normalization
    if not scaler:
        scaler = MinMaxScaler()
        desc_scaled = scaler.fit_transform(rdkit_df.values)
        return desc_scaled, scaler
    else:
        desc_scaled = scaler.transform(rdkit_df.values)
        return desc_scaled


def compute_ecfp(smi: str, radius=2, n_bits=2048) -> np.ndarray:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    bv = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(bv, arr)
    return arr


def split_train_val(samples, split="scaffold", val_ratio=0.2, seed=42):
    """
    Split train_val into train/val
    """
    if split == "scaffold":
        train_idx, val_idx = scaffold_balanced_split(
            samples, val_ratio=val_ratio, seed=seed
        )
    else:  # random
        rng = random.Random(seed)
        indices = list(range(len(samples)))
        rng.shuffle(indices)
        val_size = int(len(samples) * val_ratio)
        val_idx = indices[:val_size]
        train_idx = indices[val_size:]

    train_set = [samples[i] for i in train_idx]
    val_set = [samples[i] for i in val_idx]
    return train_set, val_set


def mean_pool_last_hidden(last_hidden_state, attention_mask):
    """
    last_hidden_state: (N, L, D)
    attention_mask: (N, L) with 1 for real tokens, 0 for padding
    return: (N, D) numpy float32
    """
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)  # (N, L, 1)
    masked = last_hidden_state * mask                                # (N, L, D)
    summed = masked.sum(dim=1)                                       # (N, D)
    lengths = mask.sum(dim=1).clamp(min=1)                           # (N, 1)
    mean = summed / lengths                                          # (N, D)
    return mean.detach().cpu().numpy().astype(np.float32)


def get_pretrained_transformer(model):
    cache_dir = "/project/pi_annagreen_umass_edu/shiyun/huggingface"

    if model == "molformer":
        model_name = "ibm/MoLFormer-XL-both-10pct"
        # model_name = "DeepChem/MoLFormer-c3-1.1B"
        # Pin remote modeling code to a revision compatible with this env's
        # transformers version (newer commits require create_bidirectional_mask,
        # absent in transformers 4.57.x).
        molformer_revision = "7b12d946c181a37f6012b9dc3b002275de070314"
        model = AutoModel.from_pretrained(model_name,
                                          cache_dir=cache_dir,
                                          deterministic_eval=True,
                                          trust_remote_code=True,
                                          revision=molformer_revision)
        tokenizer = AutoTokenizer.from_pretrained(model_name,
                                                  cache_dir=cache_dir,
                                                  trust_remote_code=True,
                                                  revision=molformer_revision)
    elif model == "chemberta":
        model_name = "DeepChem/ChemBERTa-100M-MLM"
        model = AutoModel.from_pretrained(model_name, cache_dir=cache_dir)
        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)

    model.eval()
    return tokenizer, model


class MoleculeDatasetBuilder:
    """
    Create train_val_set and test_set
    - representation: "ecfp" | "rdkit" | "unimol" | ...
    - split: "scaffold" | "random"
    """

    def __init__(
        self,
        repr_1: Literal["ecfp", "rdkit", "unimol"] = "ecfp",
        repr_2: str = None,
        split: Literal["scaffold", "random"] = "scaffold",
        val_ratio: float = 0.2,
        seed: int = 42,
        # MoleculeNet config
        molnet_root: str = "./data/MoleculeNet",
        molnet_name: str = "ESOL",
        # custom config
        custom_trainval: str = None,
        custom_test: str = None,
        smiles_col: str = "Smiles",
        target_col: str = "MTB Standardized Residuals",
    ):
        self.repr_1 = repr_1
        self.repr_2 = repr_2
        self.split = split
        self.val_ratio = val_ratio
        self.seed = seed
        self.molnet_root = molnet_root
        self.molnet_name = molnet_name

        self.custom_trainval = custom_trainval
        self.custom_test = custom_test
        self.smiles_col = smiles_col
        self.target_col = target_col

        self.scaler = None  # for rdkit descriptor normalization

    def _load_moleculenet(self):
        dataset = MoleculeNet(self.molnet_root, self.molnet_name)

        # The dataset in MoleculeNet has:
        # data.smiles / data.y
        all_samples = []
        for data in dataset:
            smiles = data.smiles
            y = float(data.y) if data.y.numel() == 1 else data.y.numpy()
            all_samples.append(
                {
                    "smiles": smiles,
                    "y": y,
                }
            )

        return all_samples
    
    def _load_huggingface_aqsoldb(self):
        """
        Load maomlab/AqSolDB from Hugging Face.

        Expected HF columns:
        - SMILES: molecule string
        - Y: aqueous solubility target
        """
        ds = load_dataset(
            "maomlab/AqSolDB",
            cache_dir=os.path.join(self.molnet_root, "huggingface")
        )

        all_samples = []

        # Usually has train/test, but this works even if more splits exist.
        for split_name in ds.keys():
            for row in ds[split_name]:
                smi = row["SMILES"]
                y = row["Y"]

                if smi is None or y is None:
                    continue

                mol = Chem.MolFromSmiles(str(smi))
                if mol is None:
                    continue

                all_samples.append({
                    "smiles": str(smi),
                    "y": float(y),
                })

        print(len(all_samples))

        return all_samples


    def _load_custom(self):
        """
        The custom dataset that has split train_val and test
        """
        assert self.custom_trainval is not None, "custom_trainval must be provided"
        assert self.custom_test is not None, "custom_test must be provided"

        def load_csv(path):
            df = pd.read_csv(path)
            samples = []
            for _, row in df.iterrows():
                smi = str(row[self.smiles_col])
                y = row[self.target_col]
                samples.append({"smiles": smi, "y": y})
            return samples

        trainval_samples = load_csv(self.custom_trainval)
        test_samples = load_csv(self.custom_test)
        return trainval_samples, test_samples

    def _add_representation(self, samples, representation, scaler=None):
        if representation == "ecfp":
            for item in samples:
                item[representation] = compute_ecfp(item["smiles"])
        elif representation == "rdkit":
            smiles_list = [item["smiles"] for item in samples]
            if not scaler:
                rdkit_mat, scaler = compute_rdkit_descriptors(smiles_list)  # (N, D)
                self.scaler = scaler
            else:
                rdkit_mat = compute_rdkit_descriptors(smiles_list, scaler=scaler)
            for item, vec in zip(samples, rdkit_mat):
                item[representation] = vec.astype(np.float32)
        elif representation == "unimol":
            smiles_list = [item["smiles"] for item in samples]
            clf = UniMolRepr(data_type='molecule',
                             remove_hs=False,
                             model_name='unimolv2',  # avaliable: unimolv1, unimolv2
                             model_size='164m',  # work when model_name is unimolv2. avaliable: 84m, 164m, 310m, 570m, 1.1B.
                             )
            unimol_repr = clf.get_repr(smiles_list, return_atomic_reprs=True)
            # cls_repr = unimol_repr['cls_repr']
            # for item, vec in zip(samples, cls_repr):
            atoms_repr = unimol_repr['atomic_reprs']  # list of N * (num_atoms, D)
            atom_repr = [np.mean(arr, axis=0) for arr in atoms_repr]  # (N, D)

            for item, vec in zip(samples, atom_repr):
                item[representation] = vec.astype(np.float32)
        elif representation in ["chemberta", "molformer"]:
            smiles_list = [item["smiles"] for item in samples]
            tokenizer, model = get_pretrained_transformer(model=representation)

            with torch.no_grad():
                enc = tokenizer(
                    smiles_list,
                    padding=True,
                    return_tensors="pt",
                )
                out = model(**enc)
                mean_repr = mean_pool_last_hidden(out.last_hidden_state, enc["attention_mask"])

            for item, vec in zip(samples, mean_repr):
                item[representation] = vec

        else:
            raise ValueError(f"Unknown representation: {representation}")

    def build(self):
        if not (self.custom_trainval and self.custom_test):  # moleculenet
            if self.molnet_name.lower() == "aqsoldb":
                all_samples = self._load_huggingface_aqsoldb()
            else:
                all_samples = self._load_moleculenet()

            # Split train_val_raw / test_raw
            if self.split == "scaffold":
                trainval_idx, test_idx = scaffold_balanced_split(
                    all_samples, val_ratio=self.val_ratio, seed=self.seed
                )
            else:  # random
                rng = random.Random(self.seed)
                indices = list(range(len(all_samples)))
                rng.shuffle(indices)
                test_size = int(len(all_samples) * self.val_ratio)
                test_idx = indices[:test_size]
                trainval_idx = indices[test_size:]

            trainval_raw = [all_samples[i] for i in trainval_idx]
            test_raw = [all_samples[i] for i in test_idx]

        else:  # custom
            trainval_raw, test_raw = self._load_custom()

        if self.repr_1 in ["ecfp", "rdkit", "unimol", "chemberta", "molformer"]:
            self._add_representation(trainval_raw, self.repr_1)
            self._add_representation(test_raw, self.repr_1, scaler=self.scaler)
        if self.repr_2 in ["ecfp", "rdkit", "unimol", "chemberta", "molformer"]:
            self._add_representation(trainval_raw, self.repr_2)
            self._add_representation(test_raw, self.repr_2, scaler=self.scaler)

        return trainval_raw, test_raw


if __name__ == "__main__":
    builder = MoleculeDatasetBuilder(
        repr_1="chemberta",
        # repr_1="unimol",
        custom_trainval="./data/train_scaffold_split.csv",
        custom_test="./data/test_scaffold_split.csv",
    )
    trainval_set, test_set = builder.build()
    print(f"TrainVal size: {len(trainval_set)} | Test size: {len(test_set)}")
    print(f"Example trainval sample: {trainval_set[0]}")

    # builder = MoleculeDatasetBuilder(
    #     repr_1="rdkit",
    #     split="scaffold",
    #     val_ratio=0.2,
    #     seed=42,
    #     molnet_name="FreeSolv",
    # )
    # trainval_set, test_set = builder.build()
    # print(f"TrainVal size: {len(trainval_set)} | Test size: {len(test_set)}")
    # print(f"Example trainval sample: {trainval_set[0]}")


"""
TrainVal size: 1422 | Test size: 136

Example trainval sample:
{
 'smiles': 'O=C1NC(CCC1(CC)C2=CC=C(N=[N+]=[N-])C=C2)=O',
 'y': -0.4199528354619971,
 'repr': array([ 6.29010856e-01, 7.48740673e-01, ...])
}
"""
