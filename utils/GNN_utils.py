import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler

from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader

from typing import List, Union
from rdkit import Chem


class FeatureScaler:
    def __init__(self, targets: List[str], replace_nan_token: float = 0.0):
        """
        :param targets: list of attributes in PyG Data to normalize, e.g., ['x', 'edge_attr']
        :param replace_nan_token: token to replace NaNs in final output
        """
        self.targets = targets
        self.replace_nan_token = replace_nan_token
        self.means = {}  # field -> np.ndarray
        self.stds = {}   # field -> np.ndarray

    def fit(self, dataset: List[Data]):
        for field in self.targets:
            all_feats = []
            for data in dataset:
                if hasattr(data, field):
                    feat = getattr(data, field).cpu().numpy().astype(float)  # shape [n, d]
                    all_feats.append(feat)

            if not all_feats:
                raise ValueError(f"No field '{field}' found in dataset.")

            X = np.concatenate(all_feats, axis=0)  # shape [N_total, dim]
            means = np.nanmean(X, axis=0)
            stds = np.nanstd(X, axis=0)

            means = np.where(np.isnan(means), 0.0, means)
            stds = np.where(np.isnan(stds) | (stds == 0), 1.0, stds)

            self.means[field] = means
            self.stds[field] = stds

    def transform(self, dataset: List[Data]) -> List[Data]:
        for data in dataset:
            for field in self.targets:
                if hasattr(data, field):
                    feat = getattr(data, field).cpu().numpy().astype(float)
                    normed = (feat - self.means[field]) / self.stds[field]
                    normed = np.where(np.isnan(normed), self.replace_nan_token, normed)
                    setattr(data, field, torch.tensor(normed, dtype=torch.float))
        return dataset

    def fit_transform(self, dataset: List[Data]) -> List[Data]:
        self.fit(dataset)
        return self.transform(dataset)


class TargetScaler:
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, dataset):
        targets = [data.y for data in dataset]
        targets = torch.stack(targets)
        self.mean = targets.mean(dim=0)
        self.std = targets.std(dim=0)
        self.std[self.std == 0] = 1.0

    def transform(self, dataset):
        for data in dataset:
            data.y = (data.y - self.mean) / self.std
        return dataset

    def fit_transform(self, dataset):
        self.fit(dataset)
        return self.transform(dataset)

    def inverse_transform(self, y):
        if isinstance(y, torch.Tensor):
            return y * self.std + self.mean
        elif isinstance(y, np.ndarray):
            std = self.std.cpu().numpy() if isinstance(self.std, torch.Tensor) else self.std
            mean = self.mean.cpu().numpy() if isinstance(self.mean, torch.Tensor) else self.mean
            return y * std + mean
        else:
            raise TypeError("Unsupported input type for inverse_transform")


# from
# https://github.com/chemprop/chemprop/blob/master/chemprop/features/featurization.py

# Atom feature sizes
MAX_ATOMIC_NUM = 100
ATOM_FEATURES = {
    "atomic_num": list(range(MAX_ATOMIC_NUM)),
    "degree": [0, 1, 2, 3, 4, 5],
    "formal_charge": [-1, -2, 1, 2, 0],
    "chiral_tag": [0, 1, 2, 3],
    "num_Hs": [0, 1, 2, 3, 4],
    "hybridization": [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2,
    ],
}

BOND_FDIM = 14


def onek_encoding_unk(value, choices):
    encoding = [0] * (len(choices) + 1)
    index = choices.index(value) if value in choices else -1
    encoding[index] = 1
    return encoding


def atom_features(atom):
    features = (
        onek_encoding_unk(atom.GetAtomicNum() - 1, ATOM_FEATURES["atomic_num"])
        + onek_encoding_unk(atom.GetTotalDegree(), ATOM_FEATURES["degree"])
        + onek_encoding_unk(atom.GetFormalCharge(), ATOM_FEATURES["formal_charge"])
        + onek_encoding_unk(int(atom.GetChiralTag()), ATOM_FEATURES["chiral_tag"])
        + onek_encoding_unk(int(atom.GetTotalNumHs()), ATOM_FEATURES["num_Hs"])
        + onek_encoding_unk(
            int(atom.GetHybridization()), ATOM_FEATURES["hybridization"]
        )
        + [1 if atom.GetIsAromatic() else 0]
        + [atom.GetMass() * 0.01]
    )  # scaled to about the same range as other features
    return features


def bond_features(bond):
    if bond is None:
        fbond = [1] + [0] * (BOND_FDIM - 1)
    else:
        bt = bond.GetBondType()
        fbond = [
            0,  # bond is not None
            bt == Chem.rdchem.BondType.SINGLE,
            bt == Chem.rdchem.BondType.DOUBLE,
            bt == Chem.rdchem.BondType.TRIPLE,
            bt == Chem.rdchem.BondType.AROMATIC,
            (bond.GetIsConjugated() if bt is not None else 0),
            (bond.IsInRing() if bt is not None else 0),
        ]
        fbond += onek_encoding_unk(int(bond.GetStereo()), list(range(6)))
    return fbond


# from
# https://github.com/chemprop/chemprop/blob/master/chemprop/nn_utils.py

def initialize_weights(model: nn.Module) -> None:
    """
    Initializes the weights of a model in place.
    :param model: An PyTorch model.
    """
    for param in model.parameters():
        if param.dim() == 1:
            nn.init.constant_(param, 0)
        else:
            nn.init.xavier_normal_(param)


class NoamLR(_LRScheduler):
    """
    Noam learning rate scheduler with piecewise linear increase and exponential decay.
    The learning rate increases linearly from init_lr to max_lr over the course of
    the first warmup_steps (where :code:`warmup_steps = warmup_epochs * steps_per_epoch`).
    Then the learning rate decreases exponentially from :code:`max_lr` to :code:`final_lr` over the
    course of the remaining :code:`total_steps - warmup_steps` (where :code:`total_steps =
    total_epochs * steps_per_epoch`). This is roughly based on the learning rate
    schedule from `Attention is All You Need <https://arxiv.org/abs/1706.03762>`_, section 5.3.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_epochs: List[Union[float, int]],
        total_epochs: List[int],
        steps_per_epoch: int,
        init_lr: List[float],
        max_lr: List[float],
        final_lr: List[float],
    ):
        """
        :param optimizer: A PyTorch optimizer.
        :param warmup_epochs: The number of epochs during which to linearly increase the learning rate.
        :param total_epochs: The total number of epochs.
        :param steps_per_epoch: The number of steps (batches) per epoch.
        :param init_lr: The initial learning rate.
        :param max_lr: The maximum learning rate (achieved after :code:`warmup_epochs`).
        :param final_lr: The final learning rate (achieved after :code:`total_epochs`).
        """
        assert (
            len(optimizer.param_groups)
            == len(warmup_epochs)
            == len(total_epochs)
            == len(init_lr)
            == len(max_lr)
            == len(final_lr)
        )

        self.num_lrs = len(optimizer.param_groups)

        self.optimizer = optimizer
        self.warmup_epochs = np.array(warmup_epochs)
        self.total_epochs = np.array(total_epochs)
        self.steps_per_epoch = steps_per_epoch
        self.init_lr = np.array(init_lr)
        self.max_lr = np.array(max_lr)
        self.final_lr = np.array(final_lr)

        self.current_step = 0
        self.lr = init_lr
        self.warmup_steps = (self.warmup_epochs * self.steps_per_epoch).astype(int)
        self.total_steps = self.total_epochs * self.steps_per_epoch
        self.linear_increment = (self.max_lr - self.init_lr) / self.warmup_steps

        self.exponential_gamma = (self.final_lr / self.max_lr) ** (
            1 / (self.total_steps - self.warmup_steps)
        )

        super(NoamLR, self).__init__(optimizer)

    def get_lr(self) -> List[float]:
        """
        Gets a list of the current learning rates.
        :return: A list of the current learning rates.
        """
        return list(self.lr)

    def step(self, current_step: int = None):
        """
        Updates the learning rate by taking a step.
        :param current_step: Optionally specify what step to set the learning rate to.
                             If None, :code:`current_step = self.current_step + 1`.
        """
        if current_step is not None:
            self.current_step = current_step
        else:
            self.current_step += 1

        for i in range(self.num_lrs):
            if self.current_step <= self.warmup_steps[i]:
                self.lr[i] = (
                    self.init_lr[i] + self.current_step * self.linear_increment[i]
                )
            elif self.current_step <= self.total_steps[i]:
                self.lr[i] = self.max_lr[i] * (
                    self.exponential_gamma[i]
                    ** (self.current_step - self.warmup_steps[i])
                )
            else:  # theoretically this case should never be reached since training should stop at total_steps
                self.lr[i] = self.final_lr[i]

            self.optimizer.param_groups[i]["lr"] = self.lr[i]


class RevIndexedData(Data):
    """
    Add revedge_index field to PyG Data.
    For every directed edge k: (i->j), revedge_index[k] = index of edge (j->i) in edge_index.
    edge_index must be bidirectional, self-loop for no edge case.
    """
    def __init__(self, orig: Data):
        super().__init__()
        if orig is None:
            return

        for key in orig.keys():
            self[key] = orig[key]

        edge_index = self.edge_index  # [2, E]
        E = edge_index.size(1)

        # O(E) (src,dst)->idx
        pairs = edge_index.t().tolist()  # List[[src, dst], ...]
        pair2idx = {(src, dst): idx for idx, (src, dst) in enumerate(pairs)}

        # O(E) find reverse edge
        revedge = torch.empty(E, dtype=torch.long)
        for idx, (src, dst) in enumerate(pairs):
            rev = pair2idx.get((dst, src), idx)  # Self-loop if not found
            revedge[idx] = rev

        self.revedge_index = revedge  # [E], torch.long

    def __inc__(self, key, value, *args, **kwargs):
        if key == "revedge_index":
            # The increment is the number of edges
            return int(self.edge_index.size(1))
        return super().__inc__(key, value)

    def __repr__(self):
        cls = self.__class__.__name__
        info = [f"{k}={tuple(v.size()) if hasattr(v, 'size') else type(v)}" for k, v in self]
        return f"{cls}({', '.join(info)})"


class RevIndexedDataset(Dataset):
    def __init__(self, orig_list):
        super().__init__()
        self.dataset = [RevIndexedData(d) for d in orig_list]

    def __getitem__(self, idx):
        return self.dataset[idx]

    def __len__(self):
        return len(self.dataset)


def smiles_to_pyg_data(smiles, y, repr=None):
    """
    Convert (smiles, y, [repr]) into PyG Data:
      - data.x: [num_atoms, node_dim]
      - data.edge_index: [2, num_edges*2] bidirectional
      - data.edge_attr: [num_edges*2, edge_dim]
      - data.y: [1]
      - data.smiles
      - data.sec_repr: fingerprint for fusion
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    # Atom feature
    x_list = [atom_features(atom) for atom in mol.GetAtoms()]
    x = torch.tensor(x_list, dtype=torch.float)

    # Bond feature and edge index (bidirectional)
    edge_index_i, edge_index_j, e_attr = [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bf = bond_features(bond)
        # i->j
        edge_index_i.append(i); edge_index_j.append(j); e_attr.append(bf)
        # j->i
        edge_index_i.append(j); edge_index_j.append(i); e_attr.append(bf)

    if len(e_attr) == 0:
        # No edge
        for i in range(mol.GetNumAtoms()):
            edge_index_i.append(i); edge_index_j.append(i); e_attr.append(bond_features(None))

    edge_index = torch.tensor([edge_index_i, edge_index_j], dtype=torch.long)
    edge_attr = torch.tensor(e_attr, dtype=torch.float)

    d = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=torch.tensor([float(y)], dtype=torch.float),
    )
    d.smiles = [smiles]
    if repr is not None:
        d.sec_repr = torch.tensor(repr, dtype=torch.float).unsqueeze(0)  # [1, D2]
    return d


def build_pyg_dataset(samples, sec_repr=None):
    """
    use_repr=True, use the foundation model's embeddings or fingerprints
    """
    data_list = []
    for s in samples:
        smi = s["smiles"]
        y = s["y"]
        fg = s.get(sec_repr) if sec_repr else None
        if isinstance(fg, np.ndarray) and fg.ndim == 1:
            repr = fg
        else:
            repr = None
        data_list.append(smiles_to_pyg_data(smi, y, repr=repr))
    return data_list


def make_loaders(train_list, val_list, test_list, batch_size, seed):
    train_set = RevIndexedDataset(train_list)
    val_set = RevIndexedDataset(val_list)
    test_set = RevIndexedDataset(test_list)

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader
