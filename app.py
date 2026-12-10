from pathlib import Path

import torch
from flask import Flask, jsonify, request

from arabic_tokenizer import ArabicBPETokenizer, batch_encode, normalize_arabic
from export_web import build_model

TOKENIZER_PATH = Path("tokenizer.json")
CORPUS_PATH = Path("data/corpus.txt")
MAX_TOKENS = 64
HEATMAP_DIMS = 64

if TOKENIZER_PATH.exists():
    tokenizer = ArabicBPETokenizer.load(TOKENIZER_PATH)
else:
    tokenizer = ArabicBPETokenizer().train(CORPUS_PATH.read_text(encoding="utf-8").splitlines())
    tokenizer.save(TOKENIZER_PATH)

model = build_model(tokenizer)

app = Flask(__name__, static_folder="docs", static_url_path="")


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.post("/api/tokenize")
def tokenize():
    text = (request.get_json(silent=True) or {}).get("text", "").strip()
    if not text:
        return jsonify(error="النص فارغ"), 400

    input_ids, attention_mask = batch_encode(tokenizer, [text], max_len=MAX_TOKENS)
    ids = input_ids[0].tolist()
    stages = model.trace(input_ids, attention_mask)

    def matrix(tensor: torch.Tensor) -> list[list[float]]:
        return [[round(v, 4) for v in row[:HEATMAP_DIMS]] for row in tensor[0].tolist()]

    return jsonify(
        original=text,
        normalized=normalize_arabic(text),
        words=tokenizer.pre_tokenize(text),
        tokens=[tokenizer.id_to_token[i] for i in ids],
        ids=ids,
        decoded=tokenizer.decode(ids),
        d_model=model.d_model,
        tensor_shape=list(stages["output"].shape),
        embeddings=matrix(stages["embeddings"]),
        positional=matrix(stages["positional"]),
        with_position=matrix(stages["with_position"]),
        attention=[[[round(v, 4) for v in row] for row in w[0].tolist()] for w in stages["attention"]],
        output=matrix(stages["output"]),
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
