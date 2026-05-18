import os
import numpy as np
from tqdm import tqdm
import torch
from torch.nn import MSELoss

from model.GNN import AttentiveFP, DMPNNEncoder
from utils.GNN_utils import NoamLR
from utils.GNN_utils import make_loaders, FeatureScaler, TargetScaler


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def train(model, train_loader, optimizer, scheduler,
          mine=None, combined_weight=None):
    model.train()
    total_loss = 0.0
    criterion = MSELoss()

    for data in train_loader:
        data = data.to(device)
        optimizer.zero_grad()
        out, _ = model(data)
        loss = criterion(out.squeeze(), data.y.squeeze())
        loss.backward()
        total_loss += loss.item() * data.num_graphs
        optimizer.step()
        scheduler.step()

    return total_loss / len(train_loader.dataset)


@torch.no_grad()
def test(model, loader, mine=None, combined_weight=None):
    model.eval()
    total_loss = 0.0
    criterion = MSELoss()

    for data in loader:
        data = data.to(device)
        out, _ = model(data)
        loss = criterion(out.squeeze(), data.y.squeeze())
        total_loss += loss.item() * data.num_graphs

    return total_loss / len(loader.dataset)


@torch.no_grad()
def get_representations(model, loader, scaler=None, sec_repr=None):
    """
    Returns:
        X: (N, emb_dim [+ D2])
        y: (N,) in ORIGINAL target units if scaler is provided, else whatever is stored in data.y
    """
    model.eval()
    embeddings = []
    repr_list = []
    y_list = []

    for data in tqdm(loader):
        data = data.to(device)

        rep = model.representation(data)  # (B, dim)
        embeddings.append(rep.detach().cpu().numpy())

        y_batch = data.y.detach().cpu().numpy()
        if scaler is not None:
            y_batch = scaler.inverse_transform(y_batch)
        y_list.append(y_batch.reshape(-1))

        if sec_repr:
            desc = data.sec_repr.detach().cpu().numpy()
            repr_list.append(desc)

    X = np.concatenate(embeddings, axis=0)
    y = np.concatenate(y_list, axis=0)

    if sec_repr:
        X_repr = np.concatenate(repr_list, axis=0)
        X = np.concatenate([X, X_repr], axis=1)

    return X, y.reshape(-1)


def run_GNN(train_list, val_list, test_list, save_dir,
            GNN="Chemprop", epochs=50, batch_size=50,
            seed=42, sec_repr=None):
    feat_scaler = FeatureScaler(targets=['x', 'edge_attr'])
    train_list = feat_scaler.fit_transform(train_list)
    val_list = feat_scaler.transform(val_list)
    test_list = feat_scaler.transform(test_list)

    tgt_scaler = TargetScaler()
    train_list = tgt_scaler.fit_transform(train_list)
    val_list = tgt_scaler.transform(val_list)
    test_list = tgt_scaler.transform(test_list)

    train_loader, val_loader, test_loader = make_loaders(
        train_list, val_list, test_list, batch_size=batch_size, seed=seed
    )

    if GNN == 'Chemprop':
        model = DMPNNEncoder(
            hidden_size=300, node_fdim=133, edge_fdim=14,
            depth=3, dropout=0
        ).to(device)
    elif GNN == 'AttentiveFP':
        model = AttentiveFP(
            in_channels=133, hidden_channels=300, out_channels=1,
            edge_dim=14, num_layers=5, num_timesteps=2, dropout=0.3
        ).to(device)
    else:
        raise ValueError(f"Unknown GNN: {GNN}")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0)

    scheduler = NoamLR(
        optimizer,
        warmup_epochs=[3],
        total_epochs=[epochs],
        steps_per_epoch=len(train_loader),
        init_lr=[1e-4],
        max_lr=[1e-3],
        final_lr=[1e-4],
    )

    best_val = float('inf')
    patience_counter = 0
    patience = 10

    for epoch in tqdm(range(1, epochs + 1)):
        loss = train(model, train_loader, optimizer, scheduler)
        val_mse = test(model, val_loader)
        test_mse = test(model, test_loader)

        if val_mse < best_val:
            best_val = val_mse
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(save_dir, 'best_GNN.pt'))
        else:
            patience_counter += 1

        print(f'Epoch: {epoch:02d}, Loss: {loss:.4f}, Val: {val_mse:.4f}, Test: {test_mse:.4f}')

        if patience_counter >= patience:
            print(f"Stop at epoch {epoch - patience_counter} with the best val loss: {best_val}")
            break

    print(f"GNN Best validation loss: {best_val} | RMSE: {np.sqrt(best_val)}")

    model.load_state_dict(torch.load(os.path.join(save_dir, 'best_GNN.pt')))

    X_pool, y_pool = get_representations(model, train_loader, scaler=tgt_scaler, sec_repr=sec_repr)
    X_val, y_val = get_representations(model, val_loader, scaler=tgt_scaler, sec_repr=sec_repr)
    X_test, y_test = get_representations(model, test_loader, scaler=tgt_scaler, sec_repr=sec_repr)

    return X_pool, y_pool, X_val, y_val, X_test, y_test


# Experiment A (fixed)
def run_GNN_on_round(train_list, val_list, test_list,
                     labeled_idx, save_dir,
                     GNN="Chemprop", epochs=50, batch_size=50,
                     seed=42, sec_repr=None,
                     feat_scaler=None, tgt_scaler=None,
                     skip_scaling=False):
    """
    Experiment A (no double-fit / no double-transform):
      - fit scalers ONCE outside the AL loop.
      - Either:
          (A1) pass RAW lists + feat_scaler/tgt_scaler + skip_scaling=False
               -> we transform here (but do NOT fit).
        OR
          (A2) pass ALREADY-SCALED lists + feat_scaler/tgt_scaler + skip_scaling=True
               -> we DO NOT transform again.

    IMPORTANT:
      - We still pass tgt_scaler into get_representations so y is inverse-transformed exactly once.
    """
    assert tgt_scaler is not None, "Need tgt_scaler so we can inverse_transform y for metrics."
    if not skip_scaling:
        assert feat_scaler is not None, "Need feat_scaler unless skip_scaling=True."

    # Subset labeled training data
    labeled_list = [train_list[i] for i in labeled_idx]

    # Only transform if inputs are raw
    if not skip_scaling:
        labeled_list = feat_scaler.transform(labeled_list)
        train_list   = feat_scaler.transform(train_list)
        val_list     = feat_scaler.transform(val_list)
        test_list    = feat_scaler.transform(test_list)

        labeled_list = tgt_scaler.transform(labeled_list)
        train_list   = tgt_scaler.transform(train_list)
        val_list     = tgt_scaler.transform(val_list)
        test_list    = tgt_scaler.transform(test_list)

    # Train loader uses ONLY labeled_list
    train_loader, val_loader, test_loader = make_loaders(
        labeled_list, val_list, test_list, batch_size=batch_size, seed=seed
    )

    if GNN == 'Chemprop':
        model = DMPNNEncoder(
            hidden_size=300, node_fdim=133, edge_fdim=14,
            depth=3, dropout=0
        ).to(device)
    elif GNN == 'AttentiveFP':
        model = AttentiveFP(
            in_channels=133, hidden_channels=300, out_channels=1,
            edge_dim=14, num_layers=5, num_timesteps=2, dropout=0.3
        ).to(device)
    else:
        raise ValueError(f"Unknown GNN: {GNN}")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0)

    scheduler = NoamLR(
        optimizer,
        warmup_epochs=[3],
        total_epochs=[epochs],
        steps_per_epoch=len(train_loader),
        init_lr=[1e-4],
        max_lr=[1e-3],
        final_lr=[1e-4],
    )

    best_val = float('inf')
    patience_counter = 0
    patience = 10

    for epoch in tqdm(range(1, epochs + 1)):
        loss = train(model, train_loader, optimizer, scheduler)
        val_mse = test(model, val_loader)
        test_mse = test(model, test_loader)

        if val_mse < best_val:
            best_val = val_mse
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(save_dir, 'best_GNN.pt'))
        else:
            patience_counter += 1

        print(f'Epoch: {epoch:02d}, Loss: {loss:.4f}, Val: {val_mse:.4f}, Test: {test_mse:.4f}')

        if patience_counter >= patience:
            print(f"Stop at epoch {epoch - patience_counter} with the best val loss: {best_val}")
            break

    print(f"GNN Best validation loss: {best_val} | RMSE: {np.sqrt(best_val)}")

    model.load_state_dict(torch.load(os.path.join(save_dir, 'best_GNN.pt')))

    pool_loader, _, _ = make_loaders(train_list, [], [], batch_size=batch_size, seed=seed)
    val_only_loader, _, _ = make_loaders(val_list, [], [], batch_size=batch_size, seed=seed)
    test_only_loader, _, _ = make_loaders(test_list, [], [], batch_size=batch_size, seed=seed)

    X_pool, y_pool = get_representations(model, pool_loader, scaler=tgt_scaler, sec_repr=sec_repr)
    X_val,  y_val  = get_representations(model, val_only_loader, scaler=tgt_scaler, sec_repr=sec_repr)
    X_test, y_test = get_representations(model, test_only_loader, scaler=tgt_scaler, sec_repr=sec_repr)

    return X_pool, y_pool, X_val, y_val, X_test, y_test
