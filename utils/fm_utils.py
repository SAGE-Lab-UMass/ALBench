import numpy as np
import torch
import copy
from transformers import AutoTokenizer, AutoModel


def mean_pool_last_hidden(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)  # (N, L, 1)
    summed = (last_hidden_state * mask).sum(dim=1)                   # (N, D)
    lengths = mask.sum(dim=1).clamp(min=1)                           # (N, 1)
    mean = summed / lengths
    return mean  # torch tensor (N, D)


# Pin MoLFormer to a revision whose remote modeling code is compatible with the
# transformers version in this env. Newer commits import
# transformers.masking_utils.create_bidirectional_mask, which does not exist in
# transformers 4.57.x, so leaving the revision unpinned breaks with an ImportError.
MOLFORMER_REVISION = "7b12d946c181a37f6012b9dc3b002275de070314"


def get_encoder_and_tokenizer(model_key):
    """
    Returns (tokenizer, encoder, hidden_dim)
    encoder is AutoModel (no task head), good for getting last_hidden_state.
    """

    cache_dir = "/project/pi_annagreen_umass_edu/shiyun/huggingface"

    if model_key == "molformer":
        model = "ibm/MoLFormer-XL-both-10pct"
        encoder = AutoModel.from_pretrained(model,
                                            cache_dir=cache_dir,
                                            deterministic_eval=True,
                                            trust_remote_code=True,
                                            revision=MOLFORMER_REVISION)
        tokenizer = AutoTokenizer.from_pretrained(model,
                                                  cache_dir=cache_dir,
                                                  trust_remote_code=True,
                                                  revision=MOLFORMER_REVISION)
    elif model_key == "chemberta":
        model = "DeepChem/ChemBERTa-100M-MLM"
        encoder = AutoModel.from_pretrained(model, cache_dir=cache_dir)
        tokenizer = AutoTokenizer.from_pretrained(model, cache_dir=cache_dir)

    else:
        raise ValueError(f"Unknown model_key: {model_key}")

    encoder.eval()
    return tokenizer, encoder


@torch.no_grad()
def encode_smiles_mean_pooled(
    smiles_list,
    tokenizer,
    encoder,
    device,
    batch_size=64,
    max_length=512,
):
    encoder.eval()
    all_vecs = []

    for i in range(0, len(smiles_list), batch_size):
        chunk = smiles_list[i:i + batch_size]
        enc = tokenizer(
            chunk,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        out = encoder(**enc)
        hidden = out.last_hidden_state  # (N, L, D)
        vec = mean_pool_last_hidden(hidden, enc["attention_mask"])  # (N, D) torch
        all_vecs.append(vec.detach().cpu())

    X = torch.cat(all_vecs, dim=0).numpy().astype(np.float32)
    return X
