# AutoEncoder Exercise — Detailed Solution

---

## Đề (viết lại)

Với từ `"hello"` và ma trận:

- `W_xh` (input -> hidden), kích thước `3 x 4`:

$$
W_{xh}=
\begin{bmatrix}
0.287027 & 0.84606 & 0.572392 & 0.486813\\
0.902874 & 0.871522 & 0.691079 & 0.18998\\
0.537524 & 0.09224 & 0.558159 & 0.491528
\end{bmatrix}
$$

- `W_hy` (hidden -> output), kích thước `4 x 3`:

$$
W_{hy}=
\begin{bmatrix}
0.37168 & 0.974829459 & 0.830034886\\
0.55141 & 0.282585823 & 0.659835709\\
0.39141 & 0.09821557 & 0.334287084\\
0.91266 & 0.32581642 & 0.144630018
\end{bmatrix}
$$

Hidden dùng `tanh`, output dùng `softmax`.

Yêu cầu:

1. Tính loss khi input là ký tự `"h"`.
2. Tính loss khi input là ký tự `"e"`.
3. Embedding vector của `"h"` là gì?

### Công thức

- One-hot $x$ cho ký tự vào.
- Hidden:

$$h = \tanh(W_{xh}x)$$

- Logits:

$$z = W_{hy}h$$

- Softmax:

$$p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

- Cross-entropy (single-label):

$$\mathcal{L} = -\log p_{y}$$

### Dữ liệu lấy từ đâu

- Ma trận và yêu cầu lấy trực tiếp từ `exercise-autoencoder.pdf` (trang 1).
- Mã hóa nhãn output theo thứ tự cột chữ: `h, e, l, o`.

### Tính toán

- Với input `"h"`:
  - $h \approx [0.279396,\ 0.717694,\ 0.491111]^T$
  - $p \approx [0.395249,\ 0.232601,\ 0.166072,\ 0.206079]$
  - $\mathcal{L}_h = -\ln(0.395249) \approx 0.928241$

- Với input `"e"`:
  - $h \approx [0.689006,\ 0.702147,\ 0.091979]^T$
  - $p \approx [0.325435,\ 0.223026,\ 0.170314,\ 0.281225]$
  - $\mathcal{L}_e = -\ln(0.223026) \approx 1.500469$

- Embedding của `"h"` là cột 1 của $W_{xh}$:

$$
v_h =
\begin{bmatrix}
0.287027\\
0.902874\\
0.537524
\end{bmatrix}
$$

---

## Đáp án nhanh

- Loss(`h`) ≈ **0.928241**
- Loss(`e`) ≈ **1.500469**
- Embedding(`h`) = **[0.287027, 0.902874, 0.537524]^T**

---

## Exam Checklist

- Xác nhận đúng **đề và block ma trận** trước khi tính.
- Kiểm tra **shape** từng phép nhân ma trận (tránh lệch chiều).
- Ghi rõ công thức dùng trước khi thay số (`tanh`, `softmax`, `cross-entropy`).
- Khi tính `softmax`, nên trừ `max(logits)` để ổn định số.
- Loss luôn lấy theo **nhãn thật**: `-ln(p_y)`.
- Làm tròn kết quả cuối cùng 4-6 chữ số thập phân và ghi đơn vị/ý nghĩa.
