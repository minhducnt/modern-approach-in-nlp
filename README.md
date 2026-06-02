# Modern Approaches in NLP — Study Notes

Cheatsheet và bài tập ôn thi cho môn **Deep Learning for NLP** (HCMUT): từ TF-IDF, logistic regression đến RNN, attention, Transformer và BERT.

## Bắt đầu nhanh

Điểm vào chính: **[`cheatsheets/README.md`](cheatsheets/README.md)** — mục lục đầy đủ lecture 1–6 và bài tập riêng.

Thứ tự đọc gợi ý: `lecture-01` → `lecture-06` (Lecture 4 BERT chi tiết ↔ Lecture 6 kiến trúc Transformer).

## Cấu trúc repo

```
modern-approach-in-nlp/
├── cheatsheets/          # Lý thuyết + bài tập (Markdown) + đề PDF
│   ├── lecture-NN-theory.md
│   ├── lecture-NN-exercises.md
│   ├── exercise-*.md / exercise-*.pdf
│   └── README.md         # Mục lục chi tiết
├── references/           # Slide/PDF gốc của khóa học
└── README.md             # File này
```

## Nội dung theo lecture

| Lecture | Chủ đề |
|---------|--------|
| [1](cheatsheets/lecture-01-theory.md) | TF-IDF, roadmap neural, logistic regression |
| [2](cheatsheets/lecture-02-theory.md) | Deep NN, word2vec, AutoEncoder, doc vector |
| [3](cheatsheets/lecture-03-theory.md) | CNN (Kim), sentiment, CNN + RNN |
| [4](cheatsheets/lecture-04-theory.md) | Pre-trained LM, BERT (MLM, NSP, fine-tune) |
| [5](cheatsheets/lecture-05-theory.md) | RNN/GRU/LSTM, Seq2Seq, attention, BERT/GPT/XLNet |
| [6](cheatsheets/lecture-06-theory.md) | Transformer, multi-head attention, encoder/decoder |

Mỗi lecture có file **bài tập** tương ứng: `lecture-NN-exercises.md`.

## Bài tập bổ sung

| Đề (PDF) | Lời giải |
|----------|----------|
| [base-exercise-cross-entropy.pdf](cheatsheets/base-exercise-cross-entropy.pdf) | [exercise-cross-entropy.md](cheatsheets/exercise-cross-entropy.md) |
| [base-exercise-language-model.pdf](cheatsheets/base-exercise-language-model.pdf) | [exercise-language-model.md](cheatsheets/exercise-language-model.md) |
| [base-exercise-tf.idf.pdf](cheatsheets/base-exercise-tf.idf.pdf) | [lecture-01-exercises](cheatsheets/lecture-01-exercises.md) (phần A) |

## Tài liệu gốc (`references/`)

- `NLP-DL-Lecture2.pdf` … `Lecture4.pdf` — slide chính khóa học
- `Slides-RNN.pdf`, `RNN-GRU.pdf` — RNN / GRU / LSTM
- `Seq2Seq-Attention-2.pdf` — Seq2Seq và attention
- `Transformer.pptx`, `Transformer-RADL-Logo-3.pptx`, `Transformer-based language model.pptx`

## Quy ước trong cheatsheet

- **Theory:** công thức LaTeX, bảng, sơ đồ mermaid.
- **Exercises:** đề → cách giải → đáp án; cuối file có *Ôn thi nhanh* và *Lỗi thường gặp*.
- Ma trận logistic (Lecture 1): mỗi mẫu = **một cột** của $X$; IDF dùng $\log_2$ khi ghi rõ trong bài.

## Môi trường local (tùy chọn)

PDF/slide xử lý có thể dùng Python trong `.venv` (đã gitignore). Ví dụ:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pypdf pymupdf python-pptx
```

## License

Tài liệu slide gốc thuộc khóa học / tác giả tương ứng. Cheatsheet trong repo này phục vụ học tập cá nhân.
