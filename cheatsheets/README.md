# NLP DL Cheatsheets

Tài liệu tóm tắt theo từng lecture, chia 2 phần:

- `theory`: công thức, khái niệm, sơ đồ.
- `exercises`: bài tập theo format đề → cách giải → đáp án.

---

## Lecture 1

- [Lecture 1 — Lý thuyết](lecture-01-theory.md)
- [Lecture 1 — Bài tập](lecture-01-exercises.md)

Chủ đề chính:

- TF-IDF và vector space model.
- Neural roadmap (bối cảnh).
- Logistic regression cho NLP.

---

## Lecture 2

- [Lecture 2 — Lý thuyết](lecture-02-theory.md)
- [Lecture 2 — Bài tập](lecture-02-exercises.md)

Chủ đề chính:

- Deep neural network notation, activation, backprop.
- Word2Vec (CBOW/Skip-gram), AutoEncoder.
- Kết hợp embedding với TF-IDF cho doc vector.

---

## Lecture 3

- [Lecture 3 — Lý thuyết](lecture-03-theory.md)
- [Lecture 3 — Bài tập](lecture-03-exercises.md)

Chủ đề chính:

- CNN cho NLP (Kim 2014), max-over-time pooling.
- Sentiment analysis: document/sentence/aspect level.
- Kiến trúc lai CNN + RNN/LSTM.

---

## Lecture 4

- [Lecture 4 — Lý thuyết](lecture-04-theory.md)
- [Lecture 4 — Bài tập](lecture-04-exercises.md)

Chủ đề chính:

- Pre-trained language models.
- BERT: MLM, NSP, Transformer encoder.
- Fine-tuning cho classification và token-level tasks.

---

## Lecture 5

- [Lecture 5 — Lý thuyết](lecture-05-theory.md)
- [Lecture 5 — Bài tập](lecture-05-exercises.md)

Chủ đề chính (gộp từ `Slides-RNN.pdf`, `RNN-GRU.pdf`, `Seq2Seq-Attention-2.pdf`, `Transformer-based language model.pptx`):

- RNN, BPTT, **GRU/LSTM (công thức cổng)**, language modeling, sampling.
- Seq2Seq encoder-decoder, teacher forcing, attention.
- BERT, GPT, XLNet và so sánh Transformer LM.

---

## Lecture 6

- [Lecture 6 — Lý thuyết](lecture-06-theory.md)
- [Lecture 6 — Bài tập](lecture-06-exercises.md)

Chủ đề chính (gộp từ `Transformer.pptx`, `Transformer-RADL-Logo-3.pptx`):

- Scaled dot-product attention, multi-head attention.
- Encoder/decoder block, positional encoding, causal mask.
- So sánh RNN-attention vs Transformer; pipeline NLP + BART/PhoBERT (tóm tắt).

---

## Extra exercises

| Đề (PDF) | Lời giải (Markdown) |
|----------|---------------------|
| [exercise-cross-entropy.pdf](exercise-cross-entropy.pdf) | [exercise-cross-entropy.md](exercise-cross-entropy.md) |
| [exercise-language-model.pdf](exercise-language-model.pdf) | [exercise-language-model.md](exercise-language-model.md) |
| [exercise-tf.idf.pdf](exercise-tf.idf.pdf) | *(ma trận TF-IDF — xem lecture-01-exercises phần A)* |

---

## Ghi chú sử dụng

- Nên đọc theo thứ tự `lecture-01` → `lecture-06` (Lecture 4 BERT chi tiết ↔ Lecture 6 kiến trúc Transformer).
- Mỗi lecture có phần **Ôn thi nhanh** và **Lỗi thường gặp** ở cuối file.
- Khi làm bài tính tay, ưu tiên theo đúng ký hiệu đã cố định trong từng file.
