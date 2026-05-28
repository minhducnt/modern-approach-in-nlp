# Seq2Seq Exercises — Detailed Solution

---

Nguồn đề:

- `exercise-seq2seq-part2-wo-attention.pdf`
- `exercise-seq2seq-part2.pdf`
- `exercise-seq2seq.pdf`

Ba file cùng một cấu trúc bài tập, khác nhau ở một số block ma trận ngẫu nhiên.

---

## 1) Đề bài (viết lại)

Cho mô hình Seq2Seq (không attention), với decoder có công thức:

$$h_1=\tanh(W_{xh}x_1 + W_{hh}h_{t-1} + b)$$

Yêu cầu:

1. Tính hidden state đầu tiên do decoder tạo ra.
2. Từ hidden state này:
   - nhân với ma trận `W_{hy}` để tạo vector logits 6 chiều
   - tính softmax
   - xác định ký tự đầu tiên decoder sinh ra
   - tính loss cho ký tự đầu tiên

---

## 2) Dữ liệu dùng để tính (block rõ nhất)

Từ `exercise-seq2seq-part2-wo-attention.pdf`:

### Decoder input matrix `W_{xh}` (3x6)

$$
W_{xh}=
\begin{bmatrix}
1&0.56&0.31&0.17&0.23&0.88\\
0.84&0.39&0.02&0.89&0.03&0.31\\
0.82&0.84&0.10&0.78&0.05&0.48
\end{bmatrix}
$$

### Thành phần hồi quy + bias tại bước đầu (đã cho trong block)

$$W_{hh}h_{t-1}+b=[0.24,\ 0.35,\ 0.54]^T$$

### Giả định token đầu vào decoder

One-hot cột 1:

$$x_1=[1,0,0,0,0,0]^T$$

---

## 3) Bước 1 — Hidden state đầu tiên

### Công thức

$$a=W_{xh}x_1 + (W_{hh}h_{t-1}+b),\quad h_1=\tanh(a)$$

### Thay số

$$W_{xh}x_1=[1,\ 0.84,\ 0.82]^T$$

$$a=[1,\ 0.84,\ 0.82]^T+[0.24,\ 0.35,\ 0.54]^T=[1.24,\ 1.19,\ 1.36]^T$$

$$h_1=\tanh([1.24,\ 1.19,\ 1.36])\approx[0.845456,\ 0.830579,\ 0.876393]^T$$

---

## 4) Bước 2 — Logits, softmax, token dự đoán, loss

Mình đưa **2 phương án** vì tài liệu có 2 block `W_{hy}` khác nhau.

## Phương án A — `W_{hy}` từ file WO-attention

$$
W_{hy}^{(A)}=
\begin{bmatrix}
0.10&0.37&0.55\\
0.06&0.07&0.23\\
0.13&0.76&0.63\\
0.03&0.20&0.24\\
0.81&0.21&0.29\\
0.63&0.91&0.11
\end{bmatrix}
$$

### Logits

$$z^{(A)}=W_{hy}^{(A)}h_1\approx[0.873876,\ 0.310438,\ 1.293277,\ 0.401814,\ 1.113395,\ 1.384867]^T$$

### Softmax

$$p^{(A)}=\text{softmax}(z^{(A)})\approx[0.150340,\ 0.085581,\ 0.228675,\ 0.093769,\ 0.191028,\ 0.250608]$$

### Token đầu tiên sinh ra

$$\hat{y}^{(A)}=\arg\max_i p_i^{(A)}=6$$

### Loss theo từng nhãn đúng khả dĩ

| Nhãn đúng (index) | Loss $-\ln p_y$ |
|---|---:|
| 1 | 1.894856 |
| 2 | 2.458294 |
| 3 | 1.475456 |
| 4 | 2.366919 |
| 5 | 1.655338 |
| 6 | 1.383865 |

---

## Phương án B — `W_{hy}` từ `exercise-seq2seq.pdf` (trang cuối)

$$
W_{hy}^{(B)}=
\begin{bmatrix}
0.60&0.88&0.81\\
0.10&0.57&0.73\\
0.34&0.79&0.41\\
0.38&0.60&0.40\\
0.57&0.15&0.99\\
0.84&0.37&1.00
\end{bmatrix}
$$

### Logits

$$z^{(B)}=W_{hy}^{(B)}h_1\approx[1.948061,\ 1.197742,\ 1.302933,\ 1.170178,\ 1.474126,\ 1.893890]^T$$

### Softmax

$$p^{(B)}\approx[0.248385,\ 0.117291,\ 0.130302,\ 0.114102,\ 0.154632,\ 0.235288]$$

### Token đầu tiên sinh ra

$$\hat{y}^{(B)}=1$$

### Loss theo từng nhãn đúng khả dĩ

| Nhãn đúng (index) | Loss $-\ln p_y$ |
|---|---:|
| 1 | 1.392775 |
| 2 | 2.143094 |
| 3 | 2.037903 |
| 4 | 2.170658 |
| 5 | 1.866710 |
| 6 | 1.446946 |

---

## 5) Kết luận sử dụng khi ôn tập

- Nếu bạn đang làm theo block WO-attention -> dùng **Phương án A**.
- Nếu bạn đang làm theo block cuối của `exercise-seq2seq.pdf` -> dùng **Phương án B**.
- Cùng một hidden $h_1$, đổi `W_{hy}` sẽ đổi logits/softmax/token dự đoán.

Mẹo khi làm thi:

1. Chốt đúng block ma trận trước khi bấm máy.
2. Luôn ghi rõ thứ tự từ điển (index 1..6).
3. Loss phải lấy đúng xác suất tại nhãn thật.

---

## Exam Checklist

- Xác nhận đúng **đề và block ma trận** trước khi tính.
- Kiểm tra **shape** từng phép nhân ma trận (tránh lệch chiều).
- Ghi rõ công thức dùng trước khi thay số (`tanh`, `softmax`, `cross-entropy`).
- Khi tính `softmax`, nên trừ `max(logits)` để ổn định số.
- Loss luôn lấy theo **nhãn thật**: `-ln(p_y)`.
- Làm tròn kết quả cuối cùng 4-6 chữ số thập phân và ghi đơn vị/ý nghĩa.
