# RNN Sentiment Exercise — Detailed Solution

---

## Đề trích được

Có `W_xh (3x4)`, `W_hh (3x3)`, bias, và câu hỏi:

1. Last hidden vector là gì?
2. Từ hidden này:
   - qua fully connected
   - softmax
   - loss nếu expected là positive.

## Đề (viết lại từ phần rõ nhất)

1. Tìm last hidden vector.  
2. Từ hidden này:
   - đi qua fully-connected `(0.3,0.6; 0.2,0.4; 0.5,0.7)`
   - qua softmax
   - tính loss với nhãn `positive`.

## Dữ liệu dùng để tính

Từ `exercise-rnn-sentiment.pdf` (block rõ nhất):

$$h_2 \approx [0.9671687494,\ 0.9702217914,\ 0.9873735426]$$

và

$$
W_{fc}=
\begin{bmatrix}
0.3&0.6\\
0.2&0.4\\
0.5&0.7
\end{bmatrix}
$$

## Công thức

$$z=h_2W_{fc},\quad p=\text{softmax}(z),\quad \mathcal{L}=-\ln p_y$$

## Tính toán

$$z\approx[0.977882,\ 1.659551]$$

$$p\approx[0.335889,\ 0.664111]$$

Vì file không ghi rõ positive là class 1 hay 2, nên có 2 khả năng:

- Nếu positive = class 1:

$$\mathcal{L}_{pos}=-\ln(0.335889)\approx1.090975$$

- Nếu positive = class 2:

$$\mathcal{L}_{pos}=-\ln(0.664111)\approx0.409306$$

---

## Đáp án nhanh

- Hidden cuối (block dùng): **h2 ≈ [0.967169, 0.970222, 0.987374]**
- Softmax: **[0.335889, 0.664111]**
- Loss positive: **1.090975** (nếu class1) hoặc **0.409306** (nếu class2)

---

## Exam Checklist

- Xác nhận đúng **đề và block ma trận** trước khi tính.
- Kiểm tra **shape** từng phép nhân ma trận (tránh lệch chiều).
- Ghi rõ công thức dùng trước khi thay số (`tanh`, `softmax`, `cross-entropy`).
- Khi tính `softmax`, nên trừ `max(logits)` để ổn định số.
- Loss luôn lấy theo **nhãn thật**: `-ln(p_y)`.
- Làm tròn kết quả cuối cùng 4-6 chữ số thập phân và ghi đơn vị/ý nghĩa.
