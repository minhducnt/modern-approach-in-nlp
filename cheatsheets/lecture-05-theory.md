# Lecture 5 — Lý thuyết

RNN → Seq2Seq + Attention → Transformer language models (BERT, GPT, XLNet).

Nguồn: `Slides-RNN.pdf`, `RNN-GRU.pdf`, `Seq2Seq-Attention-2.pdf`, `Transformer-based language model.pptx`.

---

## 0. Bức tranh tổng quát

```mermaid
flowchart LR
  rnn[RNN / GRU / LSTM] --> seq2seq[Seq2Seq Encoder-Decoder]
  seq2seq --> attn[Attention]
  attn --> trans[Transformer LM]
  trans --> bert[BERT]
  trans --> gpt[GPT]
  trans --> xlnet[XLNet]
```

| Giai đoạn | Vấn đề giải quyết |
|-----------|-------------------|
| RNN | Chuỗi biến động độ dài, phụ thuộc thời gian |
| Seq2Seq | Input/output chuỗi khác độ dài (dịch, tóm tắt) |
| Attention | Bottleneck context vector cố định |
| Transformer LM | Phụ thuộc xa + pre-train quy mô lớn |

---

## Phần A — RNN

### A.1. Tổng quan

RNN (Recurrent Neural Network) được thiết kế cho dữ liệu chuỗi:

- Input/output có thể khác độ dài giữa các mẫu.
- Chia sẻ tham số theo thời gian.
- Mang thông tin quá khứ qua hidden state.

Ví dụ ứng dụng: sentiment, speech recognition, language modeling, DNA sequence.

### A.2. Mô hình RNN cơ bản

Tại thời điểm $t$:

$$a^{\langle t \rangle} = g\left(W_{aa}a^{\langle t-1 \rangle} + W_{ax}x^{\langle t \rangle} + b_a\right)$$
$$\hat{y}^{\langle t \rangle} = g_y\left(W_{ya}a^{\langle t \rangle} + b_y\right)$$

| Ký hiệu | Ý nghĩa |
|---------|---------|
| $x^{\langle t \rangle}$ | input tại bước $t$ |
| $a^{\langle t \rangle}$ | hidden state |
| $\hat{y}^{\langle t \rangle}$ | dự đoán tại bước $t$ |

### A.3. Vì sao không dùng feed-forward thường?

- Không linh hoạt với độ dài biến đổi.
- Không tái sử dụng tri thức theo vị trí thời gian.
- Số tham số phình to nếu unroll thủ công từng vị trí.

RNN dùng cùng bộ trọng số cho mọi timestep.

### A.4. Backpropagation Through Time (BPTT)

1. Unroll mạng theo thời gian.
2. Tính loss toàn chuỗi: $\mathcal{L} = \sum_t \mathcal{L}^{\langle t \rangle}$.
3. Lan truyền ngược qua các bước thời gian.

### A.5. Các kiểu bài toán chuỗi

| Kiểu | Input | Output | Ví dụ |
|------|-------|--------|-------|
| One-to-one | 1 phần tử | 1 phần tử | phân loại ảnh cơ bản |
| One-to-many | 1 vector | chuỗi | image captioning |
| Many-to-one | chuỗi | 1 nhãn | sentiment classification |
| Many-to-many (aligned) | chuỗi | chuỗi cùng độ dài | POS tagging |
| Many-to-many (seq2seq) | chuỗi | chuỗi khác độ dài | machine translation |

### A.6. Language modeling với RNN

$$P(w_1,\ldots,w_T) = \prod_{t=1}^{T} P(w_t \mid w_{<t})$$

Loss thường dùng:

$$\mathcal{L}^{\langle t \rangle} = -\sum_{v \in V} y_v^{\langle t \rangle}\log \hat{y}_v^{\langle t \rangle}$$

### A.7. Gradient

| Vấn đề | Triệu chứng | Xử lý |
|--------|-------------|-------|
| Vanishing gradient | Khó học phụ thuộc xa | GRU, LSTM, attention, Transformer |
| Exploding gradient | Loss nhảy loạn | Gradient clipping |

### A.8. GRU (Gated Recurrent Unit)

Ký hiệu $c^{\langle t \rangle}$ là hidden/cell state tại bước $t$.

**Update gate:**

$$\Gamma_u = \sigma\left(W_u \begin{bmatrix} c^{\langle t-1 \rangle} \\ x^{\langle t \rangle} \end{bmatrix} + b_u\right)$$

**Candidate state:**

$$\tilde{c}^{\langle t \rangle} = \tanh\left(W_c \begin{bmatrix} c^{\langle t-1 \rangle} \\ x^{\langle t \rangle} \end{bmatrix} + b_c\right)$$

**Cập nhật state:**

$$c^{\langle t \rangle} = \Gamma_u \odot \tilde{c}^{\langle t \rangle} + (1-\Gamma_u) \odot c^{\langle t-1 \rangle}$$

Trực giác: $\Gamma_u \approx 1$ → giữ nhiều thông tin mới; $\Gamma_u \approx 0$ → giữ state cũ (nhớ dài hạn).

### A.9. LSTM

**Reset gate** (tùy biến thể, thường dùng trước candidate):

$$\Gamma_r = \sigma\left(W_r \begin{bmatrix} c^{\langle t-1 \rangle} \\ x^{\langle t \rangle} \end{bmatrix} + b_r\right)$$

$$\tilde{c}^{\langle t \rangle} = \tanh\left(W \begin{bmatrix} \Gamma_r \odot c^{\langle t-1 \rangle} \\ x^{\langle t \rangle} \end{bmatrix} + b\right)$$

$$\Gamma_u = \sigma(\cdots), \quad c^{\langle t \rangle} = \Gamma_u \odot \tilde{c}^{\langle t \rangle} + (1-\Gamma_u) \odot c^{\langle t-1 \rangle}$$

Output thường lấy $a^{\langle t \rangle} = c^{\langle t \rangle}$.

| | GRU | LSTM |
|---|-----|------|
| Số cổng chính | 1 update (+ reset tùy phiên bản) | forget, input, output |
| Tham số | ít hơn | nhiều hơn |
| Chuỗi dài | tốt | thường mạnh hơn GRU |

### A.10. Sampling và character-level LM

Sau huấn luyện LM, có thể **sample** chuỗi mới: mỗi bước lấy token từ phân phối $\hat{y}^{\langle t \rangle}$, đưa làm input bước sau (không teacher forcing).

**Character-level LM:** vocabulary là ký tự → chuỗi sinh linh hoạt hơn word-level nhưng dài hơn.

---

## Phần B — Seq2Seq và Attention

### B.1. Kiến trúc Seq2Seq

**Encoder** đọc chuỗi nguồn → $h_1, h_2, \ldots, h_T$.

**Decoder** sinh output từng bước:

$$P(y_t \mid y_{<t}, c)$$

Bản cơ bản nén toàn bộ input vào context vector $c$ (thường hidden state cuối).

**Teacher forcing:** ở bước $t$ đưa token thật $y_{t-1}$ vào decoder khi train.

### B.2. Bottleneck

Một vector $c$ cố định khó chứa đủ thông tin với chuỗi dài → dịch sai, mất phụ thuộc xa.

### B.3. Attention mechanism

Tại bước decoder $t$:

1. Score: $e_{t,i} = \text{score}(s_t, h_i)$ (ví dụ dot-product: $e_{t,i} = s_t^T h_i$).
2. Trọng số: $\alpha_{t,i} = \dfrac{\exp(e_{t,i})}{\sum_j \exp(e_{t,j})}$.
3. Context động: $c_t = \sum_i \alpha_{t,i} h_i$.
4. Kết hợp $c_t$ với $s_t$ để dự đoán token kế tiếp.

### B.4. Phân loại attention

| Tiêu chí | Nhóm |
|----------|------|
| Phạm vi | Global, Local |
| Cách lấy trọng số | Soft (khả vi), Hard |

Thực hành NLP thường dùng **soft attention** để train end-to-end bằng gradient.

---

## Phần C — Transformer-based language models

### C.1. Language modeling

$$P(w_1,\ldots,w_T)=\prod_{t=1}^{T}P(w_t|w_{<t})$$

Chuỗi hợp ngữ cảnh có xác suất cao hơn chuỗi lộn xộn.

### C.2. BERT

- **Bidirectional Encoder Representations from Transformers.**
- Backbone: **Transformer Encoder**.
- Pre-training: **MLM** (masked language model) + **NSP** (next sentence prediction).
- Mạnh cho understanding: classification, NER, QA.

### C.3. GPT

- **Generative Pre-trained Transformer.**
- Backbone: **Transformer Decoder** (causal mask).
- Objective: dự đoán token tiếp theo (trái → phải).
- Mạnh cho generation.

### C.4. XLNet

Giảm hạn chế BERT:

- Token `[MASK]` gây lệch pretrain vs finetune/inference.
- MLM giả định độc lập có điều kiện giữa token mask.

Ý tưởng: **permutation language modeling** — kết hợp bidirectional context và autoregressive objective.

### C.5. So sánh nhanh

| Mô hình | Backbone | Objective | Phù hợp |
|---------|----------|-----------|---------|
| BERT | Encoder | MLM (+ NSP) | Understanding |
| GPT | Decoder | Next-token | Generation |
| XLNet | Autoregressive Transformer | Permutation LM | Cân bằng hiểu + mô hình hóa chuỗi |

### C.6. Quy mô và hạn chế (GPT-3)

- Quy mô rất lớn (~175B tham số) → chi phí tính toán cao.
- Vẫn có thể sai ngữ nghĩa, thiếu nhất quán dài hạn.
- Cần cân nhắc bias, an toàn, chi phí triển khai.

---

## Liên kết Lecture 1 → 5

| Lecture | Nội dung liên quan |
|---------|-------------------|
| 1 | Logistic, cross-entropy |
| 2–3 | Embedding, CNN/RNN sentiment |
| 4 | BERT pre-train / fine-tune (chi tiết) |
| 5 | RNN → Attention → BERT/GPT/XLNet (tổng hợp chuỗi + LM) |

---

## Ôn thi nhanh

- RNN: $a^{\langle t \rangle}=g(W_{aa}a^{\langle t-1 \rangle}+W_{ax}x^{\langle t \rangle}+b_a)$; BPTT; vanishing → GRU/LSTM.
- Seq2Seq: encoder + decoder; bottleneck do $c$ cố định.
- Attention: score → softmax $\alpha_{t,i}$ → $c_t=\sum_i \alpha_{t,i}h_i$.
- BERT = encoder + MLM; GPT = decoder + next-token; XLNet = permutation LM.

---

## Lỗi thường gặp

| Sai | Đúng |
|-----|------|
| Nhầm hidden state và output RNN | Hidden là bộ nhớ trung gian |
| Dùng score attention trực tiếp làm trọng số | Phải softmax |
| BERT mặc định sinh văn bản như GPT | BERT thiên understanding; GPT thiên generation |
| GPT dùng encoder stack | GPT chuẩn dùng decoder |
| XLNet objective giống MLM BERT | XLNet dùng permutation LM |
| Teacher forcing khi inference | Teacher forcing chủ yếu khi train |
