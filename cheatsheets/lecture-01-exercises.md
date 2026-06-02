# Lecture 1 — Bài tập

---

## Phần A — TF-IDF (slide 8–11)

### Bài 1 — Tính TF-IDF (slide 11)

**Đề:** Một tài liệu có tần suất A(3), B(2), C(1). Corpus $N=10{,}000$ tài liệu; $df$: A(50), B(1300), C(250). Tính $tf$, $idf$, $tfidf$ cho từng thuật ngữ.

**Bước 0:** $\max f = 3$.

| Thuật ngữ | $tf = f/3$ | $idf = \log_2(N/df)$ | $w = tf \times idf$ |
|-----------|------------|----------------------|---------------------|
| A | $3/3 = 1$ | $\log_2(200) \approx 7{,}6$ | **7,6** |
| B | $2/3 \approx 0{,}67$ | $\log_2(7{,}69) \approx 2{,}9$ | **2,0** |
| C | $1/3 \approx 0{,}33$ | $\log_2(40) \approx 5{,}5$ | **1,8** |

**Chi tiết A:**

1. $tf_A = 3/3 = 1$
2. $idf_A = \log_2(10000/50) = \log_2(200) \approx 7{,}64 \approx 7{,}6$
3. $w_A = 1 \times 7{,}6 = 7{,}6$

**Giải thích:** A hiếm toàn corpus (50 doc) nhưng dày trong doc này → TF-IDF cao nhất. B phổ biến (1300 doc) → $idf$ thấp.

---

### Bài 2 — TF-IDF một tài liệu (slide 8–9)

**Đề:** Tài liệu có tần suất: nlp(4), deep(2), learning(1). Corpus $N=100$; $df$: nlp(10), deep(40), learning(50). Tính $tf$, $idf$, $tfidf$.

**Cách giải**

**Bước 1 — TF:** $\max f = 4$.

$$tf = \frac{f}{\max f}$$

| Thuật ngữ | $f$ | $tf$ |
|-----------|-----|------|
| nlp | 4 | $4/4 = 1$ |
| deep | 2 | $2/4 = 0{,}5$ |
| learning | 1 | $1/4 = 0{,}25$ |

**Bước 2 — IDF:** $idf_i = \log_2(N/df_i)$.

| Thuật ngữ | $df$ | $N/df$ | $idf$ |
|-----------|------|--------|-------|
| nlp | 10 | $100/10=10$ | $\log_2(10) \approx 3{,}32$ |
| deep | 40 | $100/40=2{,}5$ | $\log_2(2{,}5) \approx 1{,}32$ |
| learning | 50 | $100/50=2$ | $\log_2(2) = 1$ |

**Bước 3 — TF-IDF:** $w = tf \times idf$.

| Thuật ngữ | $tf$ | $idf$ | $w = tf \times idf$ |
|-----------|------|-------|---------------------|
| nlp | 1 | 3,32 | **3,32** |
| deep | 0,5 | 1,32 | **0,66** |
| learning | 0,25 | 1 | **0,25** |

Vector đặc trưng (một dòng): `[nlp, deep, learning] = [3{,}32,\ 0{,}66,\ 0{,}25]`.

---

## Phần B — Hồi quy logistic (slide 34–48)

### Bài 3 — Ma trận $X$, $Y$ (slide 34)

**Đề:** $n_x=3$, $m=4$. Cho:

| $i$ | $x^{(i)}$ | $y^{(i)}$ |
|-----|-----------|-----------|
| 1 | $[2,\ 0,\ 1]$ | 1 |
| 2 | $[0,\ 1,\ 0]$ | 0 |
| 3 | $[1,\ 1,\ 2]$ | 1 |
| 4 | $[0,\ 0,\ 1]$ | 0 |

Viết $X$, $Y$ đúng quy ước môn học và nêu `shape` NumPy.

**Đáp án:**

$$X = \begin{bmatrix} 2 & 0 & 1 & 0 \\ 0 & 1 & 1 & 0 \\ 1 & 0 & 2 & 1 \end{bmatrix} \in \mathbb{R}^{3 \times 4}, \quad Y = \begin{bmatrix} 1 & 0 & 1 & 0 \end{bmatrix} \in \mathbb{R}^{1 \times 4}$$

- `X.shape == (3, 4)`, `Y.shape == (1, 4)`
- Mỗi **cột** = một mẫu (không xếp theo hàng).

---

### Bài 4 — Mất mát cross-entropy (slide 36)

**Đề:** Cho dự đoán $a = \hat{y} = 0{,}8$. Tính $\mathcal{L}(a,y)$ khi (a) $y=1$, (b) $y=0$. Cái nào lớn hơn?

**Đáp án:**

$$\mathcal{L} = -\big[y\log a + (1-y)\log(1-a)\big], \quad a=0{,}8$$

| | Công thức | Giá trị (xấp xỉ) |
|---|-----------|------------------|
| (a) $y=1$ | $-\log(0{,}8)$ | **0,223** |
| (b) $y=0$ | $-\log(0{,}2)$ | **1,609** |

→ $y=0$ nhưng $a=0{,}8$ (dự đoán sai, tự tin) → **mất mát lớn hơn nhiều**.

---

### Bài 5 — Đồ thị tính toán (slide 39–41)

**Đề:** $J = 3(a + bc)$, $a=5$, $b=3$, $c=2$. Đặt $u=bc$, $v=a+u$. Tính lan truyền xuôi và $dJ/da$, $dJ/du$, $dJ/db$, $dJ/dc$.

**Xuôi:** $u=6$, $v=11$, $J=33$.

**Ngược:**

| Biến | Công thức | Kết quả |
|------|-----------|---------|
| $dJ/dv$ | $J=3v$ | 3 |
| $dJ/du$ | $3 \times 1$ | 3 |
| $dJ/db$ | $3 \times c$ | 6 |
| $dJ/dc$ | $3 \times b$ | 9 |
| $dJ/da$ | $3 \times 1$ | 3 |

**Kiểm tra:** $v$ tăng 0,001 → $J$ tăng 0,003. $b$ tăng 0,001 → $u$ tăng 0,002 → $J$ tăng 0,006.

---

### Bài 6 — Một bước lan truyền logistic (slide 42–43)

**Đề:** Một mẫu: $x_1=2$, $x_2=1$, $y=1$. Tham số $w_1=0$, $w_2=0$, $b=0$.

Tính: $z$, $a$, $\mathcal{L}$, rồi $dz$, $dw_1$, $dw_2$, $db$ (một mẫu, chưa chia $m$).

**Đáp án:**

1. $z = 0 \cdot 2 + 0 \cdot 1 + 0 = 0$
2. $a = \sigma(0) = 0{,}5$
3. $\mathcal{L} = -\log(0{,}5) \approx 0{,}693$
4. $dz = a - y = 0{,}5 - 1 = -0{,}5$
5. $dw_1 = x_1 \cdot dz = 2 \times (-0{,}5) = -1$
6. $dw_2 = 1 \times (-0{,}5) = -0{,}5$
7. $db = dz = -0{,}5$

---

### Bài 7 — Một bước gradient descent (slide 45)

**Đề:** $m=2$, $n_x=2$; $x^{(1)}=[1,0], y^{(1)}=1$; $x^{(2)}=[0,1], y^{(2)}=0$; $w=[0,0]$, $b=0$, $\alpha=0{,}1$.

Thực hiện **một vòng**: cộng dồn gradient, chia $m$, cập nhật $w,b$.

**Xuôi:** $z^{(1)}=z^{(2)}=0$ → $a^{(1)}=a^{(2)}=0{,}5$.

**Ngược (cộng dồn → chia 2):**

| $i$ | $dz$ | $dw_1$ | $dw_2$ | $db$ |
|-----|------|--------|--------|------|
| 1 | $-0{,}5$ | $-0{,}5$ | $0$ | $-0{,}5$ |
| 2 | $0{,}5$ | $0$ | $0{,}5$ | $0{,}5$ |

Sau chia $m$: $dw_1=-0{,}25$, $dw_2=0{,}25$, $db=0$.

**Cập nhật:** $w_1=0{,}025$, $w_2=-0{,}025$, $b=0$.

---

### Bài 8 — Chứng minh $dz = a - y$ (slide 43)

**Đề:** Cho $y=1$, $a=0{,}8$. Tính $da$, $\sigma'(z)$, $dz=da\cdot\sigma'(z)$ và so với $a-y$.

**Đáp án:**

- $da = -1/0{,}8 = -1{,}25$
- $\sigma'(z) = a(1-a) = 0{,}16$
- $dz = -1{,}25 \times 0{,}16 = -0{,}2$
- $a - y = -0{,}2$ ✓

---

### Bài 9 — Kích thước tensor vector hóa (slide 46–47)

**Đề:** $n_x=5$, $m=100$. Cho $X$, $w$, $b$, $Y$ đúng quy ước. Điền `shape`:

| Tensor | Shape |
|--------|-------|
| $X$ | ? |
| $w$ | ? |
| $Z = w^T X + b$ | ? |
| $A = \sigma(Z)$ | ? |
| $Y$ | ? |
| $dZ = A - Y$ | ? |
| $dw = \frac{1}{m} X\, dZ^T$ | ? |
| $db$ | ? |

**Đáp án:**

| Tensor | Shape |
|--------|-------|
| $X$ | $(5,\ 100)$ |
| $w$ | $(5,\ 1)$ |
| $Z$ | $(1,\ 100)$ |
| $A$ | $(1,\ 100)$ |
| $Y$ | $(1,\ 100)$ |
| $dZ$ | $(1,\ 100)$ |
| $dw$ | $(5,\ 1)$ |
| $db$ | scalar |

---

### Bài 10 — Thuật toán huấn luyện (slide 48)

**Đề:** Viết pseudocode một vòng lặp: (1) không vector hóa, (2) vector hóa.

**Gợi ý lời giải** — xem khối code dưới (tương ứng slide 45 & 48).

**Không vector hóa:**

```
J, dw, db = 0
for i = 1 to m:
    z = w^T x^(i) + b
    a = sigmoid(z)
    J += -[y^(i) log(a) + (1-y^(i)) log(1-a)]
    dz = a - y^(i)
    for j = 1 to n_x:
        dw_j += x_j^(i) * dz
    db += dz
J /= m;  dw /= m;  db /= m
w := w - alpha * dw
b := b - alpha * db
```

**Vector hóa:**

```
Z = w.T @ X + b
A = sigmoid(Z)
dZ = A - Y
dw = (1/m) * X @ dZ.T
db = (1/m) * sum(dZ)
w -= alpha * dw
b -= alpha * db
```

---

## Phần C — Ôn neural (12–33)

| Câu hỏi | Gợi ý trả lời ngắn |
|---------|---------------------|
| Vì sao cần neural cho NLP? (slide 13) | Embedding dense, học end-to-end, tổ hợp ngữ nghĩa |
| Seq2seq hạn chế gì? (slide 27–28) | Vector ngữ cảnh cố định, mất thông tin câu dài |
| Attention giải quyết gì? (slide 29) | Decoder “nhìn” mọi vị trí encoder với trọng số |
| Many-to-one RNN dùng khi nào? (slide 20–22) | Cả chuỗi → một nhãn (sentiment) |

---

## Ôn thi nhanh

**TF-IDF (slide 11):** $\max f$ → $tf$ → $idf=\log_2(N/df)$ → $w=tf \cdot idf$.

**Ma trận TF-IDF (đề lớp):** làm trong [base-exercise-tf.idf.pdf](base-exercise-tf.idf.pdf).

**Logistic:** $z=w^Tx+b$ → $a=\sigma(z)$ → $\mathcal{L}$ → $dz=a-y$ → $dw$, $db$ → cập nhật.

**Vector hóa:** $Z=w^TX+b$, $dZ=A-Y$, $dw=\frac{1}{m}XdZ^T$, $db=\frac{1}{m}\sum dZ$.

---

## Lỗi thường gặp

| Sai | Đúng |
|-----|------|
| $\ln$ thay $\log_2$ cho IDF | $\log_2(N/df_i)$ |
| Max TF theo cả corpus | Max **trong từng tài liệu** |
| MSE cho logistic | Cross-entropy |
| Mẫu là **hàng** của $X$ | Mẫu là **cột** |
| Quên chia $1/m$ | Luôn trung bình trên $m$ |
| $dz = y - a$ | $dz = a - y$ |
