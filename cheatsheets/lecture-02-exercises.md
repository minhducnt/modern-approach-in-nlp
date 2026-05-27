# Lecture 2 — Bài tập

---

## Phần A — Neural network cơ bản

### Bài 1 — Perceptron cổng AND (slide 9–10)

**Đề:** Cho neuron dùng hàm dấu:

$$o = \text{sgn}(w_1x_1 + w_2x_2 + b)$$

với $w_1=1$, $w_2=1$, $b=-1.5$. Tính $o$ cho 4 cặp input AND.

**Cách giải:**

| $x_1$ | $x_2$ | $z=x_1+x_2-1.5$ | $o=\text{sgn}(z)$ |
|------:|------:|----------------:|------------------:|
| 0 | 0 | -1.5 | 0 |
| 0 | 1 | -0.5 | 0 |
| 1 | 0 | -0.5 | 0 |
| 1 | 1 | 0.5 | 1 |

**Đáp án:** neuron biểu diễn đúng phép AND.

---

### Bài 2 — Vì sao XOR cần nhiều lớp? (slide 12)

**Đề:** Cho bảng chân trị XOR:

| $x_1$ | $x_2$ | $y$ |
|------:|------:|----:|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

Giải thích vì sao một mô hình tuyến tính 1 lớp không tách được XOR.

**Cách giải ngắn:**

- XOR có 2 điểm lớp 1 nằm chéo nhau.
- Không tồn tại một đường thẳng duy nhất tách 2 lớp.
- Cần ít nhất 1 hidden layer để tạo biên phi tuyến.

**Đáp án:** XOR không linearly separable nên mạng 1 lớp không đủ.

---

### Bài 3 — Forward pass 2 lớp (slide 17–18)

**Đề:** Với một mẫu:

$$x=\begin{bmatrix}1\\2\end{bmatrix},\ 
W^{[1]}=\begin{bmatrix}1 & -1\\0.5 & 1\end{bmatrix},\ 
b^{[1]}=\begin{bmatrix}0\\0\end{bmatrix}$$
$$W^{[2]}=\begin{bmatrix}1 & 2\end{bmatrix},\ 
b^{[2]}=0$$

Hidden dùng ReLU, output dùng sigmoid. Tính $z^{[1]}$, $a^{[1]}$, $z^{[2]}$, $\hat{y}$.

**Cách giải:**

1. $z^{[1]} = W^{[1]}x + b^{[1]} = \begin{bmatrix}-1\\2.5\end{bmatrix}$
2. $a^{[1]} = \text{ReLU}(z^{[1]}) = \begin{bmatrix}0\\2.5\end{bmatrix}$
3. $z^{[2]} = W^{[2]}a^{[1]} + b^{[2]} = 5$
4. $\hat{y}=\sigma(5)\approx 0.993$

**Đáp án:** mô hình dự đoán gần lớp 1.

---

## Phần B — Activation và gradient

### Bài 4 — Giá trị tại 0 (slide 20)

**Đề:** Tính:

$$\sigma(0), \qquad \tanh(0), \qquad \text{ReLU}(0)$$

**Đáp án:**

| Hàm | Giá trị |
|-----|---------|
| $\sigma(0)$ | 0.5 |
| $\tanh(0)$ | 0 |
| $\text{ReLU}(0)$ | 0 |

---

### Bài 5 — Một bước backprop lớp cuối

**Đề:** Với nhị phân:

$$a^{[L]}=0.8,\quad y=1$$

Tính $dZ^{[L]}$ dùng BCE + sigmoid.

**Cách giải:**

Với logistic + BCE:

$$dZ^{[L]} = a^{[L]} - y = 0.8 - 1 = -0.2$$

**Đáp án:** $dZ^{[L]}=-0.2$.

---

## Phần C — Word2Vec / Doc vector

### Bài 6 — CBOW mini (slide 45–47)

**Đề:** Cửa sổ ngữ cảnh có 2 từ với embedding:

$$v_1=\begin{bmatrix}1\\0\end{bmatrix},\quad
v_2=\begin{bmatrix}0\\2\end{bmatrix}$$

Tính hidden trung bình $h$.

**Cách giải:**

$$h = \frac{1}{2}(v_1 + v_2) = \frac{1}{2}\begin{bmatrix}1\\2\end{bmatrix}
= \begin{bmatrix}0.5\\1\end{bmatrix}$$

**Đáp án:** $h=[0.5,\ 1]^T$.

---

### Bài 7 — Softmax từ logits

**Đề:** Giả sử vocab có 3 từ, logits:

$$u = [1,\ 0,\ -1]$$

Tính xác suất softmax.

**Cách giải:**

$$e^u = [e^1,e^0,e^{-1}] \approx [2.718,1,0.368]$$
$$S = 2.718+1+0.368 = 4.086$$
$$\hat{y}\approx[0.665,\ 0.245,\ 0.090]$$

**Đáp án:** từ thứ nhất có xác suất cao nhất.

---

### Bài 8 — Doc vector với TF-IDF (slide 54)

**Đề:** Một tài liệu có 2 từ:

$$\text{tfidf}_1=0.8,\ \text{tfidf}_2=0.2$$
$$W_1=\begin{bmatrix}1\\3\end{bmatrix},\
W_2=\begin{bmatrix}2\\1\end{bmatrix}$$

Tính:

$$d_i=\text{tfidf}_i\cdot W_i,\qquad \text{DocVect}=\frac{d_1+d_2}{2}$$

**Cách giải:**

$$d_1=0.8\begin{bmatrix}1\\3\end{bmatrix}=\begin{bmatrix}0.8\\2.4\end{bmatrix},\quad
d_2=0.2\begin{bmatrix}2\\1\end{bmatrix}=\begin{bmatrix}0.4\\0.2\end{bmatrix}$$

$$\text{DocVect}=\frac{1}{2}\begin{bmatrix}1.2\\2.6\end{bmatrix}=
\begin{bmatrix}0.6\\1.3\end{bmatrix}$$

**Đáp án:** $\text{DocVect}=[0.6,\ 1.3]^T$.

---

## Ôn thi nhanh

- XOR là ví dụ kinh điển cho nhu cầu mạng nhiều lớp.
- Forward DNN: $a^{[0]} \to z^{[l]} \to a^{[l]}$.
- CBOW: context embeddings $\to$ average $\to$ softmax center word.
- Kết hợp TF-IDF + embedding tạo doc vector giàu ngữ nghĩa hơn.

---

## Lỗi thường gặp

| Sai | Đúng |
|-----|------|
| Nhầm $z^{[l]}$ là output cuối | $z^{[l]}$ là pre-activation từng lớp |
| Quên activation ở hidden | Luôn áp $g^{[l]}$ sau affine |
| Tính softmax thiếu mẫu số tổng | Chuẩn hóa bởi $\sum_k e^{u_k}$ |
| Cộng doc vector trực tiếp không trọng số | Dùng hệ số TF-IDF nếu đề yêu cầu |
