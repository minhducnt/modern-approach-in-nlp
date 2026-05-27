# Lecture 5 — Bài tập

RNN · Seq2Seq + Attention · Transformer LM (BERT, GPT, XLNet).

---

## Phần A — RNN

### Bài 1 — Một bước forward RNN

**Đề:** Cho:

$$a^{\langle t-1 \rangle} = \begin{bmatrix}1\\0\end{bmatrix},\ 
x^{\langle t \rangle} = \begin{bmatrix}2\\1\end{bmatrix}$$
$$W_{aa}=\begin{bmatrix}1&0\\0&1\end{bmatrix},\ 
W_{ax}=\begin{bmatrix}0.5&0\\0&0.5\end{bmatrix},\ 
b_a=\begin{bmatrix}0\\0\end{bmatrix}$$

Activation $g=\tanh$. Tính $a^{\langle t \rangle}$.

**Cách giải:**

$$z = W_{aa}a^{\langle t-1 \rangle} + W_{ax}x^{\langle t \rangle}
= \begin{bmatrix}1\\0\end{bmatrix} + \begin{bmatrix}1\\0.5\end{bmatrix}
= \begin{bmatrix}2\\0.5\end{bmatrix}$$

$$a^{\langle t \rangle} = \tanh(z) \approx \begin{bmatrix}0.964\\0.462\end{bmatrix}$$

---

### Bài 2 — Chọn kiểu RNN phù hợp

**Đề:** Ghép bài toán với kiểu kiến trúc:

1. Dự đoán sentiment của cả câu.
2. Sinh câu mô tả từ một vector ảnh.
3. Gán nhãn POS cho từng từ.

**Đáp án:**

| Bài toán | Kiểu |
|----------|------|
| 1 | Many-to-one |
| 2 | One-to-many |
| 3 | Many-to-many (aligned) |

---

### Bài 3 — Xác suất chuỗi

**Đề:** Cho $P(w_1)=0.5$, $P(w_2|w_1)=0.2$, $P(w_3|w_1,w_2)=0.1$. Tính $P(w_1,w_2,w_3)$.

**Cách giải:** $P(w_1,w_2,w_3) = 0.5 \times 0.2 \times 0.1 = 0.01$.

**Đáp án:** $0.01$.

---

### Bài 4 — Cross-entropy một timestep

**Đề:** Vocabulary 3 từ; nhãn one-hot $y=[0,1,0]$; dự đoán $\hat{y}=[0.2,0.7,0.1]$. Tính loss.

**Cách giải:** $\mathcal{L}=-\log(0.7)\approx 0.357$.

---

### Bài 5 — Vanishing gradient

**Đề:** Chuỗi rất dài, mô hình không học phụ thuộc xa. Vấn đề gì và 1 hướng khắc phục?

**Đáp án:** vanishing gradient; dùng LSTM/GRU hoặc attention/Transformer.

---

### Bài 6 — Gradient clipping

**Đề:** Loss nhảy loạn, gradient norm tăng đột biến. Làm gì?

**Đáp án:** gradient clipping; có thể giảm learning rate.

---

### Bài 6b — GRU update gate (RNN-GRU.pdf)

**Đề:** Tại bước $t$, $\Gamma_u = 0.8$, $\tilde{c}^{\langle t \rangle} = [1,\ 2]^T$, $c^{\langle t-1 \rangle} = [0,\ 1]^T$. Tính $c^{\langle t \rangle}$ (phần tử-wise).

**Cách giải:**

$$c^{\langle t \rangle} = 0.8 \cdot [1,2] + 0.2 \cdot [0,1] = [0.8,\ 1.8]$$

**Đáp án:** $[0.8,\ 1.8]^T$.

---

### Bài 6c — GRU vs LSTM

**Đề:** Nêu 1 điểm khác biệt khi chọn GRU thay vì LSTM.

**Đáp án gợi ý:** GRU ít tham số hơn, train nhanh hơn; LSTM thường mạnh hơn trên chuỗi rất dài phức tạp.

---

## Phần B — Seq2Seq và Attention

### Bài 7 — Bottleneck Seq2Seq

**Đề:** Seq2Seq dùng một context vector cho câu nguồn 60 token. Nêu 1 hệ quả tiêu cực.

**Đáp án gợi ý:** khó giữ đủ thông tin; dễ dịch sai phần cuối hoặc bỏ sót cụm quan trọng.

---

### Bài 8 — Teacher forcing

**Đề:** Khi train decoder, ở bước $t$ nên đưa token nào làm input?

**Đáp án:** token thật ở bước $t-1$ (teacher forcing).

---

### Bài 9 — Softmax attention weights

**Đề:** $e_t=[1.0,\ 2.0,\ 0.0]$. Tính $\alpha_t$.

**Cách giải:**

$$\exp(e_t)\approx [2.718,\ 7.389,\ 1.000],\quad S=11.107$$
$$\alpha_t \approx [0.245,\ 0.665,\ 0.090]$$

---

### Bài 10 — Context vector có trọng số

**Đề:** $h_1=[1,0]^T$, $h_2=[0,2]^T$, $h_3=[1,1]^T$, $\alpha_t=[0.2,0.5,0.3]$. Tính $c_t=\sum_i \alpha_{t,i}h_i$.

**Cách giải:** $c_t=[0.5,\ 1.3]^T$.

---

### Bài 11 — Dot-product score

**Đề:** $s_t=[1,2]^T$, $h_1=[2,0]^T$, $h_2=[1,1]^T$. Tính $e_{t,1}=s_t^T h_1$, $e_{t,2}=s_t^T h_2$.

**Đáp án:** $e_{t,1}=2$, $e_{t,2}=3$ → sau softmax token 2 được chú ý hơn.

---

### Bài 12 — Soft vs hard attention

**Đề:** Dịch máy, train bằng backprop — ưu tiên hard hay soft?

**Đáp án:** soft attention (khả vi).

---

### Bài 13 — Pipeline dịch máy

**Đề:** Sắp xếp: Decoder sinh token · Encoder đọc nguồn · Tính attention · Tạo $c_t$.

**Đáp án:** Encoder → attention weights → $c_t$ → Decoder.

---

## Phần C — Transformer language models

### Bài 14 — Ghép backbone

**Đề:** Ghép BERT / GPT / XLNet với A. Encoder  B. Decoder  C. Autoregressive + permutation LM.

**Đáp án:** BERT→A, GPT→B, XLNet→C.

---

### Bài 15 — Ghép objective

**Đề:** MLM · Next-token · Permutation LM → BERT / GPT / XLNet.

**Đáp án:** BERT→MLM, GPT→Next-token, XLNet→Permutation LM.

---

### Bài 16 — Xác suất chuỗi autoregressive

**Đề:** $P(w_1)=0.4$, $P(w_2|w_1)=0.5$, $P(w_3|w_1,w_2)=0.25$. Tính $P(w_1,w_2,w_3)$.

**Đáp án:** $0.05$.

---

### Bài 17 — So sánh hai câu

**Đề:** $P(S_1)=0.012$, $P(S_2)=0.003$. Câu nào tự nhiên hơn?

**Đáp án:** $S_1$.

---

### Bài 18 — Chọn mô hình cho task

**Đề:** (1) NER tiếng Việt (2) Sinh mô tả sản phẩm (3) Phân loại cảm xúc câu.

**Đáp án gợi ý:** (1) BERT/encoder (2) GPT/decoder (3) BERT/encoder.

---

### Bài 19 — Hạn chế GPT-3

**Đề:** Nêu 2 hạn chế mô hình cực lớn.

**Đáp án gợi ý:** chi phí cao; đầu ra đôi khi sai/thiếu nhất quán dài hạn.

---

### Bài 20 — Vì sao XLNet?

**Đề:** 1 hạn chế BERT mà XLNet muốn giảm.

**Đáp án gợi ý:** `[MASK]` gây lệch pretrain vs finetune/inference.

---

### Bài 21 — Đúng / Sai

**Đề:** (1) GPT dự đoán token trái→phải. (2) BERT gốc encoder-only. (3) XLNet objective giống hệt MLM BERT.

**Đáp án:** (1) Đúng (2) Đúng (3) Sai.

---

## Ôn thi nhanh

- RNN forward + BPTT; vanishing/exploding.
- Attention: $e_{t,i}$ → $\alpha_{t,i}$ → $c_t$.
- BERT/GPT/XLNet: backbone + objective + task fit.

---

## Lỗi thường gặp

| Sai | Đúng |
|-----|------|
| Tính LM bằng tổng xác suất | Nhân xác suất có điều kiện |
| Score = trọng số attention | Cần softmax |
| GPT cho NER mặc định | Encoder (BERT) thường hợp hơn |
| Teacher forcing lúc inference | Chủ yếu khi train |
