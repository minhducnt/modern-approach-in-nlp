# Lecture 6 — Lý thuyết

Kiến trúc **Transformer** (Vaswani et al., 2017) và biến thể ứng dụng NLP.

Nguồn: `Transformer.pptx`, `Transformer-RADL-Logo-3.pptx`, `Transformer-based language model.pptx` (phần LM bổ sung; chi tiết BERT xem Lecture 4).

---

## 0. Vì sao cần Transformer?

| Hạn chế RNN/Seq2Seq | Transformer khắc phục |
|---------------------|------------------------|
| Tính tuần tự → khó song song hóa | Self-attention song song theo độ dài chuỗi |
| Bottleneck context cố định | Mọi vị trí “nhìn” trực tiếp mọi vị trí (trong block) |
| Phụ thuộc xa qua nhiều bước thời gian | Đường đi thông tin ngắn hơn giữa các token |

**Attention is All You Need:** bỏ RNN trong encoder-decoder, chỉ dùng attention + FFN.

---

## 1. Từ Seq2Seq đến Transformer

### Seq2Seq + attention (RNN-based)

- Encoder RNN → chuỗi hidden states.
- Decoder RNN + attention: $Q$ từ decoder, $K,V$ từ encoder (thường $K=V$).

### Bottleneck tiếp theo

RNN vẫn tuần tự → chậm khi chuỗi dài; khó scale.

### Transformer

Encoder và decoder đều là stack các **Transformer block** (self-attention + FFN).

---

## 2. Scaled dot-product attention

Cho query $Q$, key $K$, value $V$ (ma trận):

$$\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

| Thành phần | Ý nghĩa |
|------------|---------|
| $QK^T$ | độ tương thích giữa query và từng key |
| $\sqrt{d_k}$ | scale để softmax không quá “sắc” khi $d_k$ lớn |
| softmax | trọng số attention trên các vị trí |
| nhân $V$ | tổng có trọng số của value vectors |

**Self-attention:** $Q,K,V$ cùng xuất phát từ một chuỗi (encoder hoặc decoder).

---

## 3. Multi-head attention

Thay vì một attention, dùng $h$ “đầu” song song:

$$\text{head}_i = \text{Attention}(QW_i^Q,\ KW_i^K,\ VW_i^V)$$

$$\text{MultiHead}(Q,K,V) = \text{Concat}(\text{head}_1,\ldots,\text{head}_h) W^O$$

Lợi ích: mỗi head học một kiểu quan hệ khác (cú pháp, vị trí, ngữ nghĩa cục bộ).

---

## 4. Một Encoder block

Thứ tự điển hình (Pre-LN hoặc Post-LN tùy implementation):

1. **Multi-head self-attention** (+ mask nếu cần).
2. **Add & Norm** (residual + LayerNorm).
3. **Position-wise FFN** (2 lớp linear + activation).
4. **Add & Norm**.

$$ \text{FFN}(x) = \max(0, xW_1 + b_1) W_2 + b_2 $$

Stack $N$ block → encoder output.

---

## 5. Decoder block

Khác encoder ở chỗ có **hai** attention:

1. **Masked multi-head self-attention** — token $t$ chỉ nhìn $1..t$ (causal mask, autoregressive).
2. **Encoder-decoder attention** — $Q$ từ decoder, $K,V$ từ encoder output.
3. FFN + residual + norm.

---

## 6. Positional encoding

Transformer không có thứ tự sẵn → cần mã hóa vị trí.

**Sinusoidal (paper gốc):**

$$PE_{(pos,2i)} = \sin\left(\frac{pos}{10000^{2i/d}}\right), \quad
PE_{(pos,2i+1)} = \cos\left(\frac{pos}{10000^{2i/d}}\right)$$

Input embedding = token embedding + positional encoding.

Nhiều mô hình sau dùng **learned positional embeddings**.

---

## 7. Input / output Transformer (dịch máy)

```mermaid
flowchart LR
  src[Chuỗi nguồn] --> emb_s[Embedding + PE]
  emb_s --> enc[Encoder x N]
  tgt[Chuỗi đích] --> emb_t[Embedding + PE]
  emb_t --> dec[Decoder x N]
  enc --> dec
  dec --> linear[Linear + softmax]
  linear --> out[Token dự đoán]
```

Huấn luyện: teacher forcing trên decoder; inference: sinh từng token.

---

## 8. So sánh attention trong RNN vs Transformer

| | RNN Seq2Seq + attention | Transformer |
|---|------------------------|-------------|
| $Q$ | decoder hidden | mọi vị trí decoder |
| $K,V$ | encoder hiddens | encoder/decoder representations |
| Song song | hạn chế | mạnh hơn trong encoder |
| Độ phức tạp self-attention | — | $O(n^2 \cdot d)$ theo độ dài $n$ |

---

## 9. Transformer-based language models (tóm tắt)

| Mô hình | Stack | Pre-train | Downstream |
|---------|-------|-----------|------------|
| BERT | Encoder | MLM, NSP | Fine-tune understanding |
| GPT | Decoder | Next-token | Generation, few-shot |
| XLNet | Autoregressive + permutation | PLM | Hiểu + mô hình hóa chuỗi |
| BART | Encoder-decoder | Denoising seq2seq | Generation, translation |

Chi tiết BERT fine-tune: xem `lecture-04-theory.md`.

---

## 10. Pipeline NLP (theo slide RADL)

| Giai đoạn | Ý nghĩa |
|-----------|---------|
| Tiền xử lý | tokenize, normalize |
| Biểu diễn | embedding / pre-trained LM |
| Mô hình task | classifier, seq2seq, tagger |
| Hậu xử lý | rule, format output |

**Pre-trained neural LM pipeline:** pre-train trên corpus lớn → fine-tune task nhỏ (ULMFiT, BERT, PhoBERT, BARTPho cho tiếng Việt).

---

## 11. Ứng dụng tiếng Việt (gợi ý)

- **PhoBERT:** BERT tiền huấn luyện cho tiếng Việt.
- **BARTPho:** seq2seq pre-train — phù hợp dịch, sinh văn bản khi ngôn ngữ đích gần họ ngữ Việt.

---

## Ôn thi nhanh

- Attention: $\text{softmax}(QK^T/\sqrt{d_k})V$.
- Multi-head = nhiều attention song song + concat + $W^O$.
- Encoder: self-attention + FFN; Decoder: masked self-attn + cross-attn + FFN.
- PE: thêm thông tin vị trí vào embedding.

---

## Lỗi thường gặp

| Sai | Đúng |
|-----|------|
| Bỏ mask ở decoder self-attention | Cần causal mask khi train LM/generation |
| Nhầm $d_k$ và $d_{model}$ | $d_k$ là chiều mỗi head; $d_{model}$ là chiều embedding |
| Nghĩ Transformer không cần embedding | Vẫn cần token + positional encoding |
| Self-attention $O(n)$ | Self-attention theo độ dài chuỗi là $O(n^2)$ |
