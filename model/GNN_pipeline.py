import os
import numpy as np
from tqdm import tqdm
import torch
from torch.nn import MSELoss

from model.GNN import AttentiveFP, DMPNNEncoder
from utils.GNN_utils import NoamLR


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


# Pending: need to modify
@torch.no_grad()
def get_representations(model, loader, scaler=None, fusion=False):
    model.eval()
    smiles_list = []
    embeddings = []
    y_list = []
    desc_list = []

    for data in tqdm(loader):
        data = data.to(device)

        # Forward to get representations
        rep = model.representation(data)  # shape: (B, dim)
        embeddings.append(rep.cpu().numpy())

        # Extract and inverse target
        y = data.y.cpu().numpy()
        if scaler is not None:
            y = scaler.inverse_transform(y)
        y_list.append(y)

        # (optional) get descriptor vector for fusion
        if (fusion and hasattr(data, 'rdkit')):
            desc = data.rdkit.cpu().numpy()  # shape: (B, D2)
            desc_list.append(desc)

        # Assumes `data.smiles` is a list of SMILES strings of length batch_size
        smiles_batch = data.smiles if isinstance(data.smiles, list) else list(data.smiles)
        smiles_list.extend(smiles_batch)

    # Stack all embeddings and labels
    X = np.concatenate(embeddings)  # shape: (N, emb_dim)

    if fusion:
        X_desc = np.concatenate(desc_list)  # (N, D2)
        X = np.concatenate([X, X_desc], axis=1)

    return X, y


def run_GNN(train_set, val_set, test_set, GNN, epochs, batch_size, seed, save_dir):
    if GNN == 'chemprop':
        model = DMPNNEncoder(
            hidden_size=300, node_fdim=133, edge_fdim=14,
            depth=3, dropout=0).to(device)
    elif GNN == 'AttentiveFP':
        model = AttentiveFP(
            in_channels=133, hidden_channels=300, out_channels=1,
            edge_dim=14, num_layers=5, num_timesteps=2, dropout=0.3).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=0)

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
            torch.save(model.state_dict(), os.path.join(save_dir, 'best_model.pt'))
        else:
            patience_counter += 1

        print(f'Epoch: {epoch:02d}, Loss: {loss:.4f}, Val: {val_mae:.4f}, Test: {test_mae:.4f}')

        if patience_counter >= patience:
            print(f"Stop at epoch {epoch - patience_counter} with the best val loss: {best_val}")
            break

    print(f"Best validation loss: {best_val} | RMSE: {np.sqrt(best_val)}")

    # Load the best model for final evaluation
    model.load_state_dict(torch.load(os.path.join(save_dir, 'best_model.pt')))
