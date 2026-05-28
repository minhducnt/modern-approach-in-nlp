# CNN Exercise — Detailed Solution

---

## Đề (viết lại)

Từ `"hello"` với embedding matrix `W_xh` (dùng cùng số như trên), có:

- 3-gram filter:

$$
F_3=
\begin{bmatrix}
0 & 0.7 & 0.9\\
0.2 & 0.9 & 0.7\\
0.3 & 0.3 & 0
\end{bmatrix}
$$

- 2-gram filter:

$$
F_2=
\begin{bmatrix}
0.1 & 0.5 & 0.1\\
0.3 & 0.8 & 0.1
\end{bmatrix}
$$

Yêu cầu:

1. Dùng 1-max pooling, tìm feature map cuối.
2. Từ feature map:
   - qua fully-connected `[[0.3,0.6],[0.2,0.4]]`
   - qua softmax
   - tính loss nếu nhãn mong đợi là `positive`.

### Công thức

- Conv valid stride 1:

$$c_i = \sum (X_{i:i+k-1} \odot F)$$

- 1-max pooling: lấy $\max$ của từng feature map.
- FC: $z = Wf$
- Softmax như trên.
- Loss positive: $-\ln p_{pos}$.

### Dữ liệu lấy từ đâu

- `W_xh`, filter và FC lấy từ `exercise-cnn.pdf` trang 1.
- Dãy `"hello"` -> ma trận câu dạng `5 x 3` (mỗi chữ là một hàng embedding).

### Tính toán

- 3-gram feature map:

$$[2.512974,\ 2.199284,\ 2.316297]$$

- 2-gram feature map:

$$[1.494152,\ 1.309988,\ 1.238991,\ 0.805775]$$

- Sau 1-max pooling:

$$f=[2.512974,\ 1.494152]^T$$

- FC logits:

$$z = \begin{bmatrix}0.3 & 0.6\\0.2&0.4\end{bmatrix}f
= [1.650383,\ 1.100256]^T$$

- Softmax:

$$p \approx [0.634165,\ 0.365835]$$

- Loss (positive là class 1):

$$\mathcal{L}=-\ln(0.634165)\approx 0.455446$$

---

## Đáp án nhanh

- Maxpool feature: **[2.512974, 1.494152]^T**
- Softmax output: **[0.634165, 0.365835]**
- Loss (positive): **0.455446**

---

## Exam Checklist

- Xác nhận đúng **đề và block ma trận** trước khi tính.
- Kiểm tra **shape** từng phép nhân ma trận (tránh lệch chiều).
- Ghi rõ công thức dùng trước khi thay số (`tanh`, `softmax`, `cross-entropy`).
- Khi tính `softmax`, nên trừ `max(logits)` để ổn định số.
- Loss luôn lấy theo **nhãn thật**: `-ln(p_y)`.
- Làm tròn kết quả cuối cùng 4-6 chữ số thập phân và ghi đơn vị/ý nghĩa.
