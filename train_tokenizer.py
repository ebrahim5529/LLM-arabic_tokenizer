import argparse
from pathlib import Path

from arabic_tokenizer import ArabicBPETokenizer


def main():
    parser = argparse.ArgumentParser(description="Train an Arabic BPE tokenizer.")
    parser.add_argument("--corpus", default="data/corpus.txt", help="UTF-8 text file, one or more sentences per line")
    parser.add_argument("--output", default="tokenizer.json")
    parser.add_argument("--vocab-size", type=int, default=2000)
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args()

    lines = Path(args.corpus).read_text(encoding="utf-8").splitlines()
    tokenizer = ArabicBPETokenizer().train(lines, args.vocab_size, args.min_frequency, verbose=True)
    tokenizer.save(args.output)
    print(f"Saved {args.output}: vocab={len(tokenizer)} merges={len(tokenizer.merges)}")

    sample = "اللغة العربية جميلة"
    print("Sample:", sample)
    print("Tokens:", tokenizer.tokenize(sample))
    print("IDs:   ", tokenizer.encode(sample))


if __name__ == "__main__":
    main()
