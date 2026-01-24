import os

os.environ["HF_HOME"] = "/project/pi_annagreen_umass_edu/shiyun/huggingface"

import torch
from transformers import AutoTokenizer, AutoModel


print("HF_HOME:", os.environ.get("HF_HOME"))


def test_model(model_name):
    print(f"\nTesting {model_name}")

    if model_name == "ibm/MoLFormer-XL-both-10pct":
        model = AutoModel.from_pretrained("ibm/MoLFormer-XL-both-10pct", deterministic_eval=True, trust_remote_code=True)
        tokenizer = AutoTokenizer.from_pretrained("ibm/MoLFormer-XL-both-10pct", trust_remote_code=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
    model.eval()

    smiles = ["CCO", "c1ccccc1O"]  # ethanol, phenol
    enc = tokenizer(
        smiles,
        padding=True,
        return_tensors="pt",
    )

    with torch.no_grad():
        out = model(**enc)
        hidden = out.last_hidden_state
        print("hidden shape:", hidden.shape)  # (N, L, D)

        mask = enc["attention_mask"].unsqueeze(-1)
        mean_repr = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        print("mean pooled shape:", mean_repr.shape)


if __name__ == "__main__":
    # test_model("DeepChem/ChemBERTa-100M-MLM")
    # test_model("ibm/MoLFormer-XL-both-10pct")
    test_model("DeepChem/MoLFormer-c3-1.1B")
