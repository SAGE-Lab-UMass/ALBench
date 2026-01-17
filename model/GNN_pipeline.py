import os
import numpy as np
from tqdm import tqdm
import torch
from torch.nn import MSELoss

from torch_geometric.data import DataLoader
from model.GNN import AttentiveFP, DMPNNEncoder
from utils.GNN_utils import NoamLR, RevIndexedDataset
from utils.GNN_utils import make_loaders, FeatureScaler, TargetScaler


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def train(model, train_loader, optimizer, scheduler,
          mine=None, combined_weight=None,):
    model.train()

    total_loss = 0
    for data in train_loader:
        data = data.to(device)
        optimizer.zero_grad()
        out, emb = model(data)
        criterion = MSELoss()
        loss = criterion(out.squeeze(), data.y.squeeze())
        loss.backward()
        total_loss += loss.item() * data.num_graphs

        optimizer.step()
        scheduler.step()
    return total_loss / len(train_loader.dataset)


@torch.no_grad()
def test(model, loader, mine=None, combined_weight=None):
    model.eval()

    total_loss = 0
    for data in loader:
        data = data.to(device)
        out, emb = model(data)
        criterion = MSELoss()
        loss = criterion(out.squeeze(), data.y.squeeze())
        total_loss += loss.item() * data.num_graphs

    return total_loss / len(loader.dataset)


@torch.no_grad()
def get_representations(model, loader, scaler=None, sec_repr=None):
    model.eval()
    smiles_list = []
    embeddings = []
    repr_list = []
    y_list = []

    for data in tqdm(loader):
        data = data.to(device)

        # Forward to get representations
        rep = model.representation(data)  # shape: (B, dim)
        embeddings.append(rep.cpu().numpy())

        # Extract and inverse target
        y_batch = data.y.cpu().numpy()  # (B, 1) or (B,)
        if scaler is not None:
            y_batch = scaler.inverse_transform(y_batch)
        y_list.append(y_batch.reshape(-1))

        # (optional) get descriptor vector for fusion
        if sec_repr:
            desc = data.sec_repr.cpu().numpy()  # shape: (B, D2)
            repr_list.append(desc)

        # Assumes `data.smiles` is a list of SMILES strings of length batch_size
        smiles_batch = data.smiles if isinstance(data.smiles, list) else list(data.smiles)
        smiles_list.extend(smiles_batch)

    # Stack all embeddings and labels
    X = np.concatenate(embeddings)  # shape: (N, emb_dim)
    y = np.concatenate(y_list)  # shape: (N,)

    if sec_repr:
        X_repr = np.concatenate(repr_list)  # (N, D2)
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
            depth=3, dropout=0).to(device)
    elif GNN == 'AttentiveFP':
        model = AttentiveFP(
            in_channels=133, hidden_channels=300, out_channels=1,
            edge_dim=14, num_layers=5, num_timesteps=2, dropout=0.3).to(device)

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

    for epoch in tqdm(range(1, epochs+1)):
        loss = train(model, train_loader, optimizer, scheduler)
        val_mae = test(model, val_loader)
        test_mae = test(model, test_loader)

        if val_mae < best_val:
            best_val = val_mae
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(save_dir, 'best_GNN.pt'))
        else:
            patience_counter += 1

        print(f'Epoch: {epoch:02d}, Loss: {loss:.4f}, Val: {val_mae:.4f}, Test: {test_mae:.4f}')

        if patience_counter >= patience:
            print(f"Stop at epoch {epoch - patience_counter} with the best val loss: {best_val}")
            break

    print(f"GNN Best validation loss: {best_val} | RMSE: {np.sqrt(best_val)}")

    # Load the best model for final evaluation
    model.load_state_dict(torch.load(os.path.join(save_dir, 'best_GNN.pt')))

    X_pool, y_pool = get_representations(model, train_loader, scaler=tgt_scaler, sec_repr=sec_repr)
    X_val, y_val = get_representations(model, val_loader, scaler=tgt_scaler, sec_repr=sec_repr)
    X_test, y_test = get_representations(model, test_loader, scaler=tgt_scaler, sec_repr=sec_repr)

    return X_pool, y_pool, X_val, y_val, X_test, y_test


def run_GNN_on_round(train_list_org, val_list_org, test_list_org,
                     labeled_idx, save_dir,
                     GNN="Chemprop", epochs=50, batch_size=50,
                     seed=42, sec_repr=None):
    """
    Only use train_list[labeled_idx] as the training data for GNN
    Infer train/val/test representations afterwards
    """

    # Create deep copies of the original datasets
    train_list = [d.clone() for d in train_list_org]
    val_list = [d.clone() for d in val_list_org]
    test_list = [d.clone() for d in test_list_org]

    # print("Sanity check for train_list[0]:")
    # print(train_list[0])
    # print(train_list[0].smiles)
    # print(train_list[0].x)
    # print(train_list[0].y)

    # assert train_list[0].y == train_list_org[0].y
    # assert train_list[0] is not train_list_org[0]
    # assert train_list[0].x.data_ptr() != train_list_org[0].x.data_ptr()
    # assert train_list[0].y.data_ptr() != train_list_org[0].y.data_ptr()

    labeled_list = [train_list[i] for i in labeled_idx]

    # Only fit scalers on the labeled set
    feat_scaler = FeatureScaler(targets=['x', 'edge_attr'])
    labeled_list = feat_scaler.fit(labeled_list)
    train_list = feat_scaler.transform(train_list)
    val_list = feat_scaler.transform(val_list)
    test_list = feat_scaler.transform(test_list)
    labeled_list = [train_list[i] for i in labeled_idx]

    tgt_scaler = TargetScaler()
    labeled_list = tgt_scaler.fit(labeled_list)
    train_list = tgt_scaler.transform(train_list)
    val_list = tgt_scaler.transform(val_list)
    test_list = tgt_scaler.transform(test_list)
    labeled_list = [train_list[i] for i in labeled_idx]

    # Only use the labeled initial set for training
    train_loader, val_loader, test_loader = make_loaders(
        labeled_list, val_list, test_list, batch_size=batch_size, seed=seed
    )

    if GNN == 'Chemprop':
        model = DMPNNEncoder(
            hidden_size=300, node_fdim=133, edge_fdim=14,
            depth=3, dropout=0).to(device)
    elif GNN == 'AttentiveFP':
        model = AttentiveFP(
            in_channels=133, hidden_channels=300, out_channels=1,
            edge_dim=14, num_layers=5, num_timesteps=2, dropout=0.3).to(device)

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

    for epoch in tqdm(range(1, epochs+1)):
        loss = train(model, train_loader, optimizer, scheduler)
        val_mae = test(model, val_loader)
        test_mae = test(model, test_loader)

        if val_mae < best_val:
            best_val = val_mae
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(save_dir, 'best_GNN.pt'))
        else:
            patience_counter += 1

        print(f'Epoch: {epoch:02d}, Loss: {loss:.4f}, Val: {val_mae:.4f}, Test: {test_mae:.4f}')

        if patience_counter >= patience:
            print(f"Stop at epoch {epoch - patience_counter} with the best val loss: {best_val}")
            break

    print(f"GNN Best validation loss: {best_val} | RMSE: {np.sqrt(best_val)}")

    # Load the best model for final evaluation
    model.load_state_dict(torch.load(os.path.join(save_dir, 'best_GNN.pt')))

    # Do not shuffle when getting representations
    pool_loader = DataLoader(RevIndexedDataset(train_list), batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(RevIndexedDataset(val_list), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(RevIndexedDataset(test_list), batch_size=batch_size, shuffle=False)

    X_pool, y_pool = get_representations(model, pool_loader, scaler=tgt_scaler, sec_repr=sec_repr)
    X_val, y_val = get_representations(model, val_loader, scaler=tgt_scaler, sec_repr=sec_repr)
    X_test, y_test = get_representations(model, test_loader, scaler=tgt_scaler, sec_repr=sec_repr)

    return X_pool, y_pool, X_val, y_val, X_test, y_test
