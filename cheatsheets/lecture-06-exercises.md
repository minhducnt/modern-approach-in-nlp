# Lecture 6 — Bài tập

Transformer: scaled attention, multi-head, encoder/decoder, LM variants.

---

## Phần A — Scaled dot-product attention

### Bài 1 — Kích thước ma trận attention

**Đề:** Chuỗi dài $n=4$, $d_k=8$. Ma trận $Q,K,V$ có shape lần lượt là gì (theo batch=1)?

**Đáp án:**

| Tensor | Shape |
|--------|-------|
| $Q$ | $(4, 8)$ |
| $K$ | $(4, 8)$ |
| $V$ | $(4, 8)$ |
| $QK^T$ | $(4, 4)$ |
| $\text{softmax}(QK^T/\sqrt{d_k})$ | $(4, 4)$ |
| Output | $(4, 8)$ |

---

### Bài 2 — Một hàng softmax (số nhỏ)

**Đề:** Một query, hai key; scores trước scale: $s=[2,\ 0]$, $d_k=4$. Tính trọng số attention (softmax trên 2 key).

**Cách giải:**

Scaled scores: $[2/\sqrt{4},\ 0/\sqrt{4}] = [1,\ 0]$.

$$\exp([1,0]) \approx [2.718,\ 1],\quad Z \approx 3.718$$

$$\alpha \approx [0.731,\ 0.269]$$

**Đáp án:** $\alpha_1 \approx 0.73$, $\alpha_2 \approx 0.27$.

---

### Bài 3 — Weighted sum giá trị

**Đề:** $\alpha=[0.6,\ 0.4]$, $v_1=[1,0]^T$, $v_2=[0,2]^T$. Tính output $o = 0.6 v_1 + 0.4 v_2$.

**Đáp án:** $o = [0.6,\ 0.8]^T$.

---

## Phần B — Multi-head và encoder/decoder

### Bài 4 — Số head

**Đề:** $d_{model}=512$, mỗi head $d_k=d_v=64$. Có bao nhiêu head?

**Cách giải:** $h = d_{model}/d_k = 512/64 = 8$.

**Đáp án:** 8 heads.

---

### Bài 5 — Mask trong decoder

**Đề:** Vì sao decoder self-attention cần causal mask?

**Đáp án gợi ý:** khi sinh token tại $t$, không được “nhìn” token tương lai $>t$ — giống autoregressive LM.

---

### Bài 6 — Thứ tự khối trong encoder block

**Đề:** Sắp xếp: LayerNorm+residual · Multi-head self-attention · FFN.

**Đáp án (Post-LN kinh điển):**

1. Self-attention → residual → norm
2. FFN → residual → norm

*(Pre-LN đổi thứ tự norm trước sublayer.)*

---

## Phần C — So sánh và ứng dụng

### Bài 7 — RNN attention vs self-attention

**Đề:** Trong RNN Seq2Seq, $K$ và $V$ thường lấy từ đâu? Trong encoder Transformer self-attention, $Q,K,V$ lấy từ đâu?

**Đáp án:**

| | $Q$ | $K,V$ |
|---|-----|-------|
| RNN Seq2Seq | decoder state | encoder states |
| Encoder self-attn | cùng chuỗi input | cùng chuỗi input |

---

### Bài 8 — Chọn mô hình

**Đề:** (1) Dịch EN→VI (2) Phân loại cảm xúc câu (3) Sinh tiếp tục đoạn văn.

Gợi ý: Encoder-decoder Transformer / BERT / GPT.

**Đáp án gợi ý:**

| Task | Mô hình |
|------|---------|
| 1 | Seq2seq Transformer hoặc BART |
| 2 | BERT (encoder) |
| 3 | GPT (decoder LM) |

---

### Bài 9 — Độ phức tạp

**Đề:** Chuỗi dài $n$ tăng gấp đôi. Self-attention (một layer) tăng bậc bao nhiêu theo $n$?

**Đáp án:** $O(n^2)$ → tăng ~4 lần (gấp đôi mỗi chiều của ma trận $n\times n$).

---

### Bài 10 — Positional encoding

**Đề:** Nếu bỏ positional encoding, Transformer có biết thứ tự từ không? Giải thích ngắn.

**Đáp án:** không (self-attention permutation-equivariant nếu không có PE); mọi hoán vị vị trí cho embedding giống nhau về cơ chế attention.

---

## Ôn thi nhanh

- $\text{Attention} = \text{softmax}(QK^T/\sqrt{d_k})V$.
- Decoder: causal mask.
- Encoder: full self-attention.
- Độ phức tạp self-attn: $O(n^2 d)$.

---

## Lỗi thường gặp

| Sai | Đúng |
|-----|------|
| Quên chia $\sqrt{d_k}$ | Scale trong công thức chuẩn |
| Dùng full attention ở decoder train | Cần mask tam giác |
| Nhầm cross-attention với self-attention | Cross: $Q$ decoder, $K,V$ encoder |
