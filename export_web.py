"""Export the tokenizer and model weights to docs/ so the page can run in the browser (GitHub Pages)."""

import json
import shutil
from pathlib import Path

import torch

from arabic_tokenizer import ArabicBPETokenizer, ArabicTransformerEncoder

DOCS = Path("docs")


def build_model(tokenizer: ArabicBPETokenizer) -> ArabicTransformerEncoder:
    torch.manual_seed(0)
    return ArabicTransformerEncoder(vocab_size=len(tokenizer), pad_id=tokenizer.pad_id).eval()


def main():
    tokenizer = ArabicBPETokenizer.load("tokenizer.json")
    model = build_model(tokenizer)
    layer = model.encoder.layers[0]

    tensors, chunks, offset = {}, [], 0
    for name, tensor in model.state_dict().items():
        if name.startswith("positional_encoding."):
            continue
        flat = tensor.detach().float().contiguous().view(-1)
        tensors[name] = {"offset": offset, "shape": list(tensor.shape)}
        chunks.append(flat)
        offset += flat.numel()

    DOCS.mkdir(exist_ok=True)
    torch.cat(chunks).numpy().astype("<f4").tofile(DOCS / "model.bin")
    manifest = {
        "config": {
            "vocab_size": len(tokenizer),
            "d_model": model.d_model,
            "nhead": layer.self_attn.num_heads,
            "num_layers": len(model.encoder.layers),
            "dim_feedforward": layer.linear1.out_features,
            "layer_norm_eps": layer.norm1.eps,
        },
        "tensors": tensors,
    }
    (DOCS / "model.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    shutil.copy("tokenizer.json", DOCS / "tokenizer.json")
    print(f"Exported {offset} weights ({offset * 4 / 1e6:.2f} MB) to {DOCS}/")


if __name__ == "__main__":
    main()
