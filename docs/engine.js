// محرك يعمل في المتصفح: نفس منطق arabic_tokenizer في Python (التطبيع، BPE، المحول)
// In-browser engine mirroring the Python arabic_tokenizer package (normalization, BPE, Transformer)
(function (root) {
  const WORD_BOUNDARY = "▁";
  const SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"];
  const DIACRITICS = /[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]/g;
  const ALEF_VARIANTS = /[إأآٱ]/g;
  const PRE_TOKENIZE = /[\p{L}\p{N}_]+|[^\p{L}\p{N}_\s]/gu;

  function normalizeArabic(text) {
    return text
      .replace(DIACRITICS, "")
      .replace(/\u0640/g, "")
      .replace(ALEF_VARIANTS, "ا")
      .replace(/ى/g, "ي")
      .replace(/[٠-٩]/g, d => String(d.charCodeAt(0) - 0x0660))
      .replace(/\s+/g, " ")
      .trim();
  }

  class Tokenizer {
    constructor({ vocab, merges }) {
      this.vocab = vocab;
      this.idToToken = Object.fromEntries(Object.entries(vocab).map(([t, i]) => [i, t]));
      this.mergeRanks = new Map(merges.map(([a, b], rank) => [a + "\u0000" + b, rank]));
      this.cache = new Map();
      [this.padId, this.unkId, this.bosId, this.eosId] = SPECIAL_TOKENS.map(t => vocab[t]);
    }

    get size() { return Object.keys(this.vocab).length; }

    preTokenize(text) { return normalizeArabic(text).match(PRE_TOKENIZE) || []; }

    bpeWord(word) {
      if (this.cache.has(word)) return this.cache.get(word);
      let symbols = [WORD_BOUNDARY, ...word];
      while (symbols.length > 1) {
        let best = -1, bestRank = Infinity;
        for (let i = 0; i < symbols.length - 1; i++) {
          const rank = this.mergeRanks.get(symbols[i] + "\u0000" + symbols[i + 1]);
          if (rank !== undefined && rank < bestRank) { bestRank = rank; best = i; }
        }
        if (best < 0) break;
        const [a, b] = [symbols[best], symbols[best + 1]];
        const merged = [];
        for (let i = 0; i < symbols.length; i++) {
          if (i < symbols.length - 1 && symbols[i] === a && symbols[i + 1] === b) { merged.push(a + b); i++; }
          else merged.push(symbols[i]);
        }
        symbols = merged;
      }
      this.cache.set(word, symbols);
      return symbols;
    }

    tokenize(text) { return this.preTokenize(text).flatMap(w => this.bpeWord(w)); }

    encode(text, maxLen = 64) {
      const ids = this.tokenize(text).map(t => this.vocab[t] ?? this.unkId);
      return [this.bosId, ...ids, this.eosId].slice(0, maxLen);
    }

    decode(ids) {
      return ids.map(i => this.idToToken[i] ?? "[UNK]")
        .filter(t => !SPECIAL_TOKENS.includes(t))
        .join("").replaceAll(WORD_BOUNDARY, " ").trim();
    }
  }

  // --- عمليات المصفوفات / Matrix helpers (row-major Float32Array weights) ---
  function linear(x, weight, bias, outDim) {
    const inDim = x[0].length;
    return x.map(row => {
      const out = new Float64Array(outDim);
      for (let o = 0; o < outDim; o++) {
        let s = bias ? bias[o] : 0;
        const base = o * inDim;
        for (let i = 0; i < inDim; i++) s += weight[base + i] * row[i];
        out[o] = s;
      }
      return out;
    });
  }

  function layerNorm(x, gamma, beta, eps) {
    return x.map(row => {
      const n = row.length;
      let mean = 0; for (const v of row) mean += v; mean /= n;
      let variance = 0; for (const v of row) variance += (v - mean) ** 2; variance /= n;
      const inv = 1 / Math.sqrt(variance + eps);
      return row.map((v, i) => (v - mean) * inv * gamma[i] + beta[i]);
    });
  }

  const add = (a, b) => a.map((row, i) => row.map((v, j) => v + b[i][j]));

  function positionalEncoding(seqLen, d) {
    return Array.from({ length: seqLen }, (_, pos) => {
      const row = new Float64Array(d);
      for (let i = 0; i < d; i += 2) {
        const angle = pos * Math.exp(i * (-Math.log(10000) / d));
        row[i] = Math.sin(angle);
        if (i + 1 < d) row[i + 1] = Math.cos(angle);
      }
      return row;
    });
  }

  class TransformerEncoder {
    constructor(manifest, buffer) {
      this.config = manifest.config;
      const data = new Float32Array(buffer);
      this.w = {};
      for (const [name, { offset, shape }] of Object.entries(manifest.tensors)) {
        this.w[name] = data.subarray(offset, offset + shape.reduce((a, b) => a * b, 1));
      }
    }

    selfAttention(x, p) {
      const { d_model: d, nhead } = this.config;
      const hd = d / nhead, n = x.length;
      const qkv = linear(x, this.w[p + "self_attn.in_proj_weight"], this.w[p + "self_attn.in_proj_bias"], 3 * d);
      const context = Array.from({ length: n }, () => new Float64Array(d));
      const avg = Array.from({ length: n }, () => new Float64Array(n));
      for (let h = 0; h < nhead; h++) {
        const qo = h * hd, ko = d + h * hd, vo = 2 * d + h * hd;
        for (let i = 0; i < n; i++) {
          const scores = new Float64Array(n);
          let max = -Infinity;
          for (let j = 0; j < n; j++) {
            let s = 0;
            for (let k = 0; k < hd; k++) s += qkv[i][qo + k] * qkv[j][ko + k];
            scores[j] = s / Math.sqrt(hd);
            if (scores[j] > max) max = scores[j];
          }
          let sum = 0;
          for (let j = 0; j < n; j++) { scores[j] = Math.exp(scores[j] - max); sum += scores[j]; }
          for (let j = 0; j < n; j++) {
            const a = scores[j] / sum;
            avg[i][j] += a / nhead;
            for (let k = 0; k < hd; k++) context[i][qo + k] += a * qkv[j][vo + k];
          }
        }
      }
      const out = linear(context, this.w[p + "self_attn.out_proj.weight"], this.w[p + "self_attn.out_proj.bias"], d);
      return { out, weights: avg };
    }

    // نفس حساب ArabicTransformerEncoder.trace في PyTorch (طبقات post-norm مع ReLU)
    // Same computation as ArabicTransformerEncoder.trace in PyTorch (post-norm layers with ReLU)
    trace(ids) {
      const { d_model: d, num_layers, dim_feedforward: ff, layer_norm_eps: eps } = this.config;
      const emb = this.w["token_embedding.weight"];
      const scale = Math.sqrt(d);
      const embeddings = ids.map(id => Float64Array.from(emb.subarray(id * d, (id + 1) * d), v => v * scale));
      const positional = positionalEncoding(ids.length, d);
      let x = add(embeddings, positional);
      const withPosition = x;
      const attention = [];
      for (let l = 0; l < num_layers; l++) {
        const p = `encoder.layers.${l}.`;
        const { out, weights } = this.selfAttention(x, p);
        attention.push(weights);
        x = layerNorm(add(x, out), this.w[p + "norm1.weight"], this.w[p + "norm1.bias"], eps);
        const hidden = linear(x, this.w[p + "linear1.weight"], this.w[p + "linear1.bias"], ff).map(r => r.map(v => Math.max(0, v)));
        const ffOut = linear(hidden, this.w[p + "linear2.weight"], this.w[p + "linear2.bias"], d);
        x = layerNorm(add(x, ffOut), this.w[p + "norm2.weight"], this.w[p + "norm2.bias"], eps);
      }
      return { embeddings, positional, withPosition, attention, output: x };
    }
  }

  async function loadEngine(baseUrl = ".") {
    const [tok, manifest, buffer] = await Promise.all([
      fetch(`${baseUrl}/tokenizer.json`).then(r => r.json()),
      fetch(`${baseUrl}/model.json`).then(r => r.json()),
      fetch(`${baseUrl}/model.bin`).then(r => r.arrayBuffer()),
    ]);
    return makeEngine(tok, manifest, buffer);
  }

  // يعيد نفس شكل استجابة /api/tokenize في app.py
  // Returns the same response shape as /api/tokenize in app.py
  function makeEngine(tok, manifest, buffer, heatmapDims = 64) {
    const tokenizer = new Tokenizer(tok);
    const model = new TransformerEncoder(manifest, buffer);
    const matrix = m => m.map(row => Array.from(row.slice(0, heatmapDims), v => +v.toFixed(4)));
    return {
      tokenizer,
      model,
      run(text) {
        const ids = tokenizer.encode(text);
        const s = model.trace(ids);
        return {
          original: text,
          normalized: normalizeArabic(text),
          words: tokenizer.preTokenize(text),
          tokens: ids.map(i => tokenizer.idToToken[i]),
          ids,
          decoded: tokenizer.decode(ids),
          d_model: model.config.d_model,
          tensor_shape: [1, ids.length, model.config.d_model],
          embeddings: matrix(s.embeddings),
          positional: matrix(s.positional),
          with_position: matrix(s.withPosition),
          attention: s.attention.map(w => w.map(r => Array.from(r, v => +v.toFixed(4)))),
          output: matrix(s.output),
        };
      },
    };
  }

  const api = { normalizeArabic, Tokenizer, TransformerEncoder, loadEngine, makeEngine };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.ArabicEngine = api;
})(typeof window !== "undefined" ? window : globalThis);
