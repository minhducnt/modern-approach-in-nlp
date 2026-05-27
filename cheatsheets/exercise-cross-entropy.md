# Cross-Entropy — Bài tập (Logistic Regression)

---

## Bài tập: cross-entropy giữa hai phân phối

Cross-entropy giữa 2 phân phối $p$ và $q$ trên tập nhãn $L$:

$$H(p, q) = -\sum_{y \in L} p(y)\log q(y)$$

Trong binary classification (nhãn $y \in \{0,1\}$), với dự đoán $\tilde{y} \in (0,1)$ là xác suất $P(y=1 \mid x)$:

$$p(y) = [P(y=1), P(y=0)]$$
$$q(y) = [\tilde{y}, 1-\tilde{y}]$$

Cross-entropy (tương đương binary cross-entropy) rút gọn:

$$\mathcal{L}(\tilde{y}, y) = -\big[y\log(\tilde{y}) + (1-y)\log(1-\tilde{y})\big]$$

---

## Đề (từ `exercise-cross-entropy.pdf`)

Cho bài toán nhị phân với tập nhãn $L=\{1,0\}$. Vector $X=[2,1,3]$ có nhãn thật $y=0$.

1. Xác định phân phối xác suất tương ứng với $y$ trên $L$.
2. Dùng logistic regression với $W=[0.2, 0.7, 0.4]$ và sigmoid để tính $\tilde{y}$ và phân phối xác suất tương ứng.
3. Tính cross-entropy giữa $y$ và $\tilde{y}$.

---

## Lời giải

### 1) Phân phối của nhãn thật $y=0$

Vì nhãn thật là $0$ nên phân phối one-hot trên $L=\{1,0\}$ là:

$$p(y=1)=0,\qquad p(y=0)=1$$

Nếu viết vector theo thứ tự $[1,0]$:

$$p = [0, 1]$$

---

### 2) Logistic regression: tính $\tilde{y}$ và phân phối dự đoán

Tính logit:

$$z = X \cdot W = 2\cdot0.2 + 1\cdot0.7 + 3\cdot0.4 = 0.4 + 0.7 + 1.2 = 2.3$$

Áp sigmoid:

$$\tilde{y} = \sigma(z) = \frac{1}{1+e^{-2.3}} \approx 0.9098$$

Phân phối dự đoán trên $L=\{1,0\}$:

$$q(y=1)=\tilde{y}\approx 0.9098,\qquad q(y=0)=1-\tilde{y}\approx 0.0902$$

Nếu viết vector theo thứ tự $[1,0]$:

$$q \approx [0.9098, 0.0902]$$

---

### 3) Cross-entropy giữa $y$ và $\tilde{y}$

Vì $y=0$ nên:

$$\mathcal{L}(\tilde{y}, y) = -\log(1-\tilde{y})$$

Thay $\tilde{y}\approx 0.9098$:

$$\mathcal{L} \approx -\log(0.0902)$$

Nếu dùng log tự nhiên (chuẩn trong ML):

$$\mathcal{L} \approx -\ln(0.0902) \approx 2.406$$

Nếu dùng log cơ số 2:

$$\mathcal{L}_2 \approx -\log_2(0.0902) \approx 3.471$$

**Kết luận:** với nhãn thật $y=0$ nhưng dự đoán $\tilde{y}\approx 0.91$ (rất tự tin về lớp 1), cross-entropy **lớn**.

---

## Ôn thi nhanh

- Logistic: $z=X\cdot W$, $\tilde{y}=\sigma(z)$.
- BCE: $\mathcal{L}=-[y\log \tilde{y} + (1-y)\log(1-\tilde{y})]$.
- Với $y=0$: $\mathcal{L}=-\log(1-\tilde{y})$; với $y=1$: $\mathcal{L}=-\log(\tilde{y})$.

---

## Lỗi thường gặp

| Sai | Đúng |
|-----|------|
| Nhầm $\tilde{y}$ là nhãn | $\tilde{y}$ là xác suất $P(y=1\mid x)$ |
| Dùng $-\log(\tilde{y})$ khi $y=0$ | $y=0$ thì dùng $-\log(1-\tilde{y})$ |
| Quên ghi rõ cơ số log | Mặc định ML dùng $\ln$; nếu dùng $\log_2$ thì nói rõ |
