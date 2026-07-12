import copy
import torch
import numpy as np
import torch.nn as nn

from utils.fm_utils import get_encoder_and_tokenizer, mean_pool_last_hidden


# Structure from MoLFormer paper
class FMRegressor(nn.Module):
    def __init__(self, encoder: nn.Module, hidden_dim: int):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=0.1),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state
        h = mean_pool_last_hidden(h, attention_mask)  # (N, D)
        y = self.head(h).squeeze(-1)                  # (N,)
        return y


def fine_tune_encoder_once(
    model_key,
    init_smiles, init_y,
    val_smiles, val_y,
    device=None,
    lr=2e-5,
    weight_decay=0.01,
    epochs=50,
    batch_size=32,
    max_length=512,
    patience=5,
    tokenizer=None,
    encoder=None,
):
    """
    Supervised fine-tune encoder + head on initial labeled set.
    Returns: (tokenizer, fine_tuned_encoder)
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    if tokenizer is None or encoder is None:
        tokenizer, encoder = get_encoder_and_tokenizer(model_key)
    encoder = encoder.to(device)

    for p in encoder.parameters():
        p.requires_grad = True

    hidden_dim = encoder.config.hidden_size
    model = FMRegressor(encoder=encoder, hidden_dim=hidden_dim).to(device)
    model.train()

    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    # simple dataset
    idx_train = np.arange(len(init_smiles))

    def make_batches(indices, bs):
        for start in range(0, len(indices), bs):
            yield indices[start:start + bs]

    def collate(smiles_list, y_array, batch_idx):
        smiles_batch = [smiles_list[j] for j in batch_idx]
        y_batch = torch.tensor(y_array[batch_idx], dtype=torch.float32)

        enc = tokenizer(
            smiles_batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return enc, y_batch

    def eval_loss(smiles_list, y_array):
        """Full-dataset evaluation loss (mean over batches)."""
        model.eval()
        losses = []
        idx_eval = np.arange(len(smiles_list))
        with torch.no_grad():
            for batch_idx in make_batches(idx_eval, batch_size):
                enc, y_batch = collate(smiles_list, y_array, batch_idx)
                enc = {k: v.to(device) for k, v in enc.items()}
                y_batch = y_batch.to(device)

                pred = model(**enc)
                loss = loss_fn(pred, y_batch)
                losses.append(float(loss.item()))
        model.train()
        return float(np.mean(losses)) if losses else float("nan")

    # Early stopping bookkeeping
    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for ep in range(epochs):
        np.random.shuffle(idx_train)

        train_batch_losses = []
        for batch_idx in make_batches(idx_train, batch_size):
            enc, y_batch = collate(init_smiles, init_y, batch_idx)
            enc = {k: v.to(device) for k, v in enc.items()}
            y_batch = y_batch.to(device)

            pred = model(**enc)
            loss = loss_fn(pred, y_batch)

            loss.backward()
            optim.step()
            optim.zero_grad(set_to_none=True)

            train_batch_losses.append(float(loss.item()))

        train_loss = float(np.mean(train_batch_losses)) if train_batch_losses else float("nan")

        val_loss = eval_loss(val_smiles, val_y)
        print(f"Epoch {ep+1}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}", flush=True)

        # check improvement
        if best_val > val_loss:
            best_val = val_loss
            bad_epochs = 0
            # store best weights (encoder+head)
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping at epoch {ep+1} (best val_loss={best_val:.4f})", flush=True)
                break

    # Restore best weights if we used validation
    model.eval()
    model.load_state_dict(best_state)

    # Freeze encoder for embedding extraction
    fine_tuned_encoder = model.encoder
    fine_tuned_encoder.eval()
    for p in fine_tuned_encoder.parameters():
        p.requires_grad = False

    return tokenizer, fine_tuned_encoder
