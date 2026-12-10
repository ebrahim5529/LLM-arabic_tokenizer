# LLM-arabic_tokenizer

**نظام تحويل النص العربي إلى معرفات الرموز (Token IDs) على نمط المحولات (Transformer)**
**A Transformer-style system that turns Arabic text into token IDs**

مشروع تعليمي مكتوب بـ Python وPyTorch يشرح الخطوة الأولى في أي نموذج لغوي كبير (LLM): كيف يتحول النص العربي إلى أرقام يفهمها النموذج، ثم كيف تمر هذه الأرقام عبر طبقات المحول.

An educational Python + PyTorch project that shows the first step of every Large Language Model (LLM): how Arabic text becomes numbers the model understands, and how those numbers flow through a Transformer.

**🔗 التجربة المباشرة / Live demo:** <https://ebrahim5529.github.io/LLM-arabic_tokenizer/>

![الواجهة / Web interface](docs/images/home.png)

---

## المحتويات / Contents

- [المميزات / Features](#المميزات--features)
- [مراحل النظام / Pipeline](#مراحل-النظام--pipeline)
- [هيكل المشروع / Project structure](#هيكل-المشروع--project-structure)
- [التثبيت / Installation](#التثبيت--installation)
- [طرق الاستخدام / Usage](#طرق-الاستخدام--usage)
- [شرح المكونات / How it works](#شرح-المكونات--how-it-works)
- [الواجهة الرسومية / Web interface](#الواجهة-الرسومية--web-interface)
- [تطوير المشروع / Next steps](#تطوير-المشروع--next-steps)

---

## المميزات / Features

| العربية | English |
|---|---|
| تطبيع النص العربي: إزالة التشكيل والتطويل وتوحيد أشكال الألف والياء | Arabic normalization: diacritics, tatweel, Alef and Yaa forms |
| مقسم BPE مكتوب من الصفر بدون مكتبات خارجية | Byte-Pair-Encoding tokenizer written from scratch |
| رموز خاصة `[PAD]` `[UNK]` `[BOS]` `[EOS]` | Special tokens `[PAD]` `[UNK]` `[BOS]` `[EOS]` |
| نموذج Transformer Encoder بـ PyTorch مع ترميز موضعي جيبي | PyTorch Transformer encoder with sinusoidal positional encoding |
| دفتر Jupyter يشرح كل خطوة بالعربية والإنجليزية | Bilingual Jupyter notebook walking through every step |
| واجهة ويب (Flask) تعرض كل مرحلة برسوم بيانية | Flask web UI that visualizes every stage with charts |
| نسخة تعمل في المتصفح على GitHub Pages بنفس أوزان النموذج | Browser version on GitHub Pages using the same model weights |

---

## مراحل النظام / Pipeline

```mermaid
flowchart LR
    A["النص الأصلي<br/>Raw text"] --> B["1. التطبيع<br/>Normalize"]
    B --> C["2. الكلمات<br/>Pre-tokenize"]
    C --> D["3. رموز BPE<br/>Subword tokens"]
    D --> E["4. المعرفات<br/>Token IDs"]
    E --> F["5. التضمين<br/>Embedding"]
    F --> G["6. الترميز الموضعي<br/>Positional encoding"]
    G --> H["7. الانتباه الذاتي<br/>Self-attention"]
    H --> I["8. المخرجات<br/>Contextual vectors"]
```

مثال / Example:

```text
النص      : اللغةُ العربيّةُ جميلة
بعد التطبيع: اللغة العربية جميلة
الرموز     : [BOS] ▁اللغة ▁العربية ▁جمي لة [EOS]
المعرفات   : [2, 114, 85, 153, 141, 3]
المخرجات   : tensor of shape [1, 6, 128]
```

العلامة `▁` تعني بداية كلمة جديدة. الكلمة غير الموجودة كاملة في المفردات تُقسم إلى أجزاء أصغر، مثل `جميلة → ▁جمي + لة`.

The `▁` marker means the start of a new word. Words missing from the vocabulary are split into smaller known pieces, e.g. `جميلة → ▁جمي + لة`.

---

## هيكل المشروع / Project structure

```text
.
├── arabic_tokenizer/          # الحزمة الأساسية / Core package
│   ├── normalize.py           # تطبيع النص العربي / Arabic normalization
│   ├── bpe.py                 # مقسم BPE / BPE tokenizer
│   └── model.py               # نموذج المحول بـ PyTorch / PyTorch Transformer
├── data/corpus.txt            # نصوص التدريب / Training corpus
├── arabic_tokens.ipynb        # دفتر Jupyter التعليمي / Tutorial notebook
├── train_tokenizer.py         # تدريب المقسم من سطر الأوامر / CLI training script
├── export_web.py              # تصدير المقسم والأوزان إلى docs/ / Export tokenizer + weights to docs/
├── app.py                     # خادم الواجهة (Flask) / Web server
├── docs/                      # موقع GitHub Pages / GitHub Pages site
│   ├── index.html             # صفحة الواجهة والرسوم / Web page and charts
│   ├── engine.js              # نسخة JavaScript من المقسم والمحول / JS port of tokenizer + Transformer
│   ├── tokenizer.json         # نسخة من المقسم / Tokenizer copy
│   ├── model.json, model.bin  # أوزان النموذج المصدّرة / Exported model weights
│   └── images/                # صور README / README screenshots
├── tokenizer.json             # المقسم المدرَّب / Trained tokenizer
└── requirements.txt
```

---

## التثبيت / Installation

```bash
git clone https://github.com/ebrahim5529/LLM-arabic_tokenizer.git
cd LLM-arabic_tokenizer
```

باستخدام conda / With conda:

```bash
conda activate base
pip install -r requirements.txt
```

أو ببيئة افتراضية / Or with a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

المتطلبات / Requirements: Python 3.10+، PyTorch، Flask، Jupyter.

---

## طرق الاستخدام / Usage

### 1. دفتر Jupyter / Jupyter Notebook

```bash
jupyter notebook arabic_tokens.ipynb
```

الدفتر يشرح كل مرحلة بخلية مستقلة: التطبيع، تدريب المقسم، التحويل إلى معرفات، تجهيز الدفعات، ثم تمريرها عبر المحول.

The notebook covers each stage in its own cell: normalization, tokenizer training, encoding, batching, and the Transformer forward pass.

### 2. واجهة الويب / Web interface

```bash
python app.py
```

ثم افتح / Then open: <http://127.0.0.1:5000>

مع الخادم تُحسب النتائج بـ PyTorch. وعند فتح الصفحة بدون خادم (مثل GitHub Pages) تُحسب في المتصفح بـ `docs/engine.js`، ويظهر المحرك المستخدم أعلى الصفحة.

With the server, results come from PyTorch. Without a server (e.g. GitHub Pages), they are computed in the browser by `docs/engine.js`; the page shows which engine was used.

### 3. تدريب المقسم على نصوصك / Train on your own corpus

```bash
python train_tokenizer.py --corpus data/corpus.txt --vocab-size 2000 --output tokenizer.json
```

| الخيار / Option | الوصف / Description | الافتراضي / Default |
|---|---|---|
| `--corpus` | ملف نصوص UTF-8 / UTF-8 text file | `data/corpus.txt` |
| `--vocab-size` | حجم المفردات المطلوب / Target vocabulary size | `2000` |
| `--min-frequency` | أقل تكرار لدمج زوج / Minimum pair frequency to merge | `2` |
| `--output` | ملف الحفظ / Output file | `tokenizer.json` |

بعد إعادة تدريب المقسم، صدّره إلى نسخة الويب / After retraining, export it for the web version:

```bash
python export_web.py
```

### 4. الاستخدام من Python / Python API

```python
from arabic_tokenizer import ArabicBPETokenizer, ArabicTransformerEncoder, batch_encode

# تحميل المقسم / Load the tokenizer
tokenizer = ArabicBPETokenizer.load("tokenizer.json")

# النص ← معرفات / Text -> IDs
ids = tokenizer.encode("اللغة العربية جميلة")
print(ids)                     # [2, 114, 85, 153, 141, 3]
print(tokenizer.decode(ids))   # اللغة العربية جميلة

# دفعة من الجمل كموترات / Batch of sentences as tensors
input_ids, attention_mask = batch_encode(tokenizer, ["اللغة العربية جميلة", "العلم نور"])

# تمريرها عبر المحول / Run them through the Transformer
model = ArabicTransformerEncoder(vocab_size=len(tokenizer), pad_id=tokenizer.pad_id).eval()
hidden = model(input_ids, attention_mask)
print(hidden.shape)            # torch.Size([2, 6, 128])

# مخرجات كل مرحلة / Output of every stage
stages = model.trace(input_ids, attention_mask)
print(stages.keys())           # embeddings, positional, with_position, attention, output
```

---

## شرح المكونات / How it works

### 1. التطبيع / Normalization — `normalize.py`

يوحّد الكتابات المختلفة للكلمة نفسها حتى تحصل على المعرف نفسه.
Different spellings of the same word are unified so they share one token ID.

| القاعدة / Rule | قبل / Before | بعد / After |
|---|---|---|
| إزالة التشكيل / Remove diacritics | العَرَبِيَّة | العربية |
| إزالة التطويل / Remove tatweel | جميلـــة | جميلة |
| توحيد الألف / Unify Alef | أ إ آ ٱ | ا |
| توحيد الياء / Unify Yaa | ى | ي |
| الأرقام الهندية / Arabic-Indic digits | ٤٠٠ | 400 |

### 2. مقسم BPE / BPE tokenizer — `bpe.py`

1. يبدأ بالحروف المفردة كمفردات أولية. / Start with single characters as the vocabulary.
2. يعدّ كل زوج متجاور من الرموز في النصوص. / Count every adjacent pair of symbols.
3. يدمج الزوج الأكثر تكرارا في رمز جديد. / Merge the most frequent pair into a new token.
4. يكرر حتى يصل إلى حجم المفردات المطلوب. / Repeat until the target vocabulary size.

الرموز الخاصة / Special tokens:

| الرمز / Token | المعرف / ID | الاستخدام / Purpose |
|---|---|---|
| `[PAD]` | 0 | الحشو لتساوي أطوال الجمل / Padding |
| `[UNK]` | 1 | رمز غير معروف / Unknown |
| `[BOS]` | 2 | بداية الجملة / Beginning of sequence |
| `[EOS]` | 3 | نهاية الجملة / End of sequence |

### 3. نموذج المحول / Transformer model — `model.py`

```text
input_ids  [batch, seq]
   │  nn.Embedding × √d_model
   ▼
embeddings [batch, seq, 128]
   │  + sinusoidal positional encoding
   ▼
TransformerEncoder (2 layers, 4 heads, feed-forward 256)
   ▼
output     [batch, seq, 128]
```

`attention_mask` يمنع النموذج من الانتباه إلى رموز الحشو `[PAD]`.
`attention_mask` stops the model from attending to `[PAD]` tokens.

---

## الواجهة الرسومية / Web interface

تعرض الواجهة كل مرحلة برسم بياني. اضغط على أي مرحلة في المخطط للانتقال إليها، ومرّر الفأرة فوق الخرائط الحرارية لرؤية القيم.

Every stage is visualized. Click a stage in the pipeline to jump to it, and hover over heatmaps to see exact values.

| تسلسل المراحل / Pipeline | معرفات الرموز / Token IDs |
|---|---|
| ![pipeline](docs/images/pipeline.png) | ![token ids](docs/images/token-ids.png) |

| الترميز الموضعي / Positional encoding | الانتباه الذاتي / Self-attention |
|---|---|
| ![positional encoding](docs/images/positional-encoding.png) | ![attention](docs/images/attention.png) |

### النشر على GitHub Pages / Deploying to GitHub Pages

1. `python export_web.py` لتحديث ملفات `docs/` / to refresh `docs/`.
2. ارفع التغييرات / Push: `git push`.
3. من **Settings → Pages** اختر **Deploy from a branch**، والفرع `main`، والمجلد `/docs`.
   In **Settings → Pages** choose **Deploy from a branch**, branch `main`, folder `/docs`.

نسخة JavaScript مطابقة لـ PyTorch: نفس المعرفات، وفرق القيم أقل من 0.0001.
The JavaScript port matches PyTorch: identical token IDs, numeric differences below 0.0001.

---

## تطوير المشروع / Next steps

- **نصوص أكبر / Larger corpus:** ملف `data/corpus.txt` الحالي صغير (حجم المفردات 256). استبدله بنصوص عربية أكبر مثل ويكيبيديا العربية للحصول على مفردات أفضل.
  The bundled corpus is tiny (256 tokens). Replace it with a large Arabic corpus such as Arabic Wikipedia.
- **تدريب النموذج / Train the model:** أوزان المحول حاليا عشوائية. يمكن تدريبه على مهمة مثل التنبؤ بالرمز المحجوب (Masked Language Modeling).
  The Transformer weights are random. Train it on a task such as Masked Language Modeling.
- **حفظ النموذج / Save the model:** باستخدام `torch.save(model.state_dict(), "model.pt")`.
