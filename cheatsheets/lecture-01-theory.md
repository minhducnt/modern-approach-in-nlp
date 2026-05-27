# Lecture 1 — Lý thuyết

---

## 0. Bài toán ML trong NLP

| Loại | Đầu ra | Ví dụ NLP | Mô hình bài 1 |
|------|--------|-----------|---------------|
| Phân loại nhị phân | $y \in \{0,1\}$ | spam / không spam, tích cực / tiêu cực | **Hồi quy logistic** |
| Phân loại đa lớp | $y \in \{1,\ldots,K\}$ | chủ đề tin tức | Ngoài phạm vi bài 1 (thường one-vs-all) |
| Hồi quy | $y \in \mathbb{R}$ | điểm đánh giá | Không dùng sigmoid |

**Luồng học bài 1:** ML cổ điển (TF-IDF) → lộ trình neural (bối cảnh) → logistic regression (phân loại văn bản).

---

## 1. ML cổ điển: TF-IDF

### Pipeline NLP (tổng quan)

```mermaid
flowchart LR
  text[Văn bản thô] --> pre[Tiền xử lý]
  pre --> feat[Trích đặc trưng]
  feat --> model[Mô hình]
  model --> infer[Suy luận]
  infer --> out[Đầu ra]
```

| Giai đoạn | Ví dụ bước | Trong bài 1 |
|-----------|------------|-------------|
| Tiền xử lý | tokenization, PoS, stopword | Chuẩn bị văn bản |
| Trích đặc trưng | TF-IDF, BoW | **§1** |
| Mô hình | hồi quy logistic | **§3** |
| Suy luận | $\hat{y}$, ngưỡng 0,5 | Nhãn dự đoán |
| Đầu ra | sentiment, classification, NER, … | Ứng dụng cuối |

*Mỗi ngôn ngữ có pipeline riêng (EN, ES, AR, …); cấu trúc giống nhau.*

### Mô hình không gian vector (vector space model)

- Mỗi **tài liệu** = một **vector** trong không gian các thuật ngữ.
- Tập **n tài liệu**, **t thuật ngữ** → ma trận thuật ngữ–tài liệu (term–document matrix).

### Ma trận thuật ngữ–tài liệu

|       | T₁   | T₂   | … | Tₜ   |
|-------|------|------|---|------|
| D₁    | w₁₁  | w₂₁  | … | wₜ₁  |
| D₂    | w₁₂  | w₂₂  | … | wₜ₂  |
| …     | …    | …    | … | …    |
| Dₙ    | w₁ₙ  | w₂ₙ  | … | wₜₙ  |

- **wᵢⱼ** = trọng số thuật ngữ *i* trong tài liệu *j*
- **0** = không có hoặc không quan trọng trong tài liệu đó

### TF (term frequency)

Thuật ngữ càng hay gặp trong **một tài liệu** → càng gợi ý chủ đề tài liệu đó.

$$f_{ij} = \text{số lần xuất hiện thuật ngữ } i \text{ trong tài liệu } j$$

$$tf_{ij} = \frac{f_{ij}}{\max_k f_{kj}} \quad \text{(max chỉ trong cùng tài liệu } j\text{)}$$

### IDF (inverse document frequency)

Thuật ngữ xuất hiện trong **quá nhiều tài liệu** → ít giúp phân biệt chủ đề.

$$df_i = \text{số tài liệu chứa thuật ngữ } i$$

$$idf_i = \log_2\left(\frac{N}{df_i}\right), \quad N = \text{tổng số tài liệu}$$

- **Sức phân biệt** của thuật ngữ
- **log₂** làm giảm độ “bùng” khi $N/df_i$ rất lớn (không dùng ln)

### TF-IDF

$$w_{ij} = tf_{ij} \cdot idf_i = tf_{ij} \cdot \log_2\left(\frac{N}{df_i}\right)$$

**Trực giác:** tần suất cao **trong doc này** + hiếm **trong corpus** → trọng số cao. Có nhiều cách gán trọng số khác; **TF-IDF thường hoạt động tốt** trong thực nghiệm.

### So sánh cách trích đặc trưng văn bản

| Cách | Ý nghĩa $x_j$ | Ưu | Nhược |
|------|----------------|-----|--------|
| BoW (đếm) | Số lần xuất hiện từ $j$ | Đơn giản | Ưu tiên từ dài / lặp nhiều |
| BoW nhị phân | 1 nếu có từ $j$, else 0 | Gọn | Mất thông tin tần suất |
| **TF-IDF** | Trọng số quan trọng từ $j$ | Giảm từ phổ biến toàn corpus | Cần thống kê $df$, $N$ |

Vector $\mathbf{x} \in \mathbb{R}^{n_x}$ thường **thưa** (sparse): hầu hết $x_j = 0$ → đưa vào hồi quy logistic (§3).

---

## 2. Lộ trình NLP neural (bối cảnh)

### Vì sao chuyển sang neural?

| Hạn chế ML cổ điển | Neural khắc phục |
|--------------------|------------------|
| One-hot / TF-IDF thưa, chiều cao | **Embedding** dense, chiều thấp |
| Đặc trưng tay (TF-IDF) | Học **end-to-end** |
| Khó tổ hợp ngữ nghĩa từ | **Compositionality** qua lớp ẩn |

### Cột mốc chính

| Cột mốc | Ý chính | Ví dụ |
|---------|---------|-------|
| Mô hình ngôn ngữ neural | $P(w_t \mid w_{t-k},\ldots,w_{t-1})$ | Bengio (2003) |
| Học đa nhiệm | Encoder chung, nhiều head | — |
| Word embedding | Vector dense, tương tự ngữ nghĩa | word2vec, GloVe |
| RNN | $h_t = f(h_{t-1}, x_t)$ nhớ ngữ cảnh chuỗi | Elman RNN |
| Kiến trúc RNN | Xem bảng dưới | sentiment, MT, POS |
| Cải tiến | Nhiều tầng, **BiRNN** | quá khứ + tương lai |
| GRU | Cổng, ít tham số hơn LSTM | Cho et al. |
| Seq2seq | Encoder → context → Decoder | MT, tóm tắt |
| Hạn chế seq2seq | Context vector cố định = **nút thắt** | chuỗi dài |
| Attention | $\alpha_{ti}$ chọn phần encoder cần nhìn | Bahdanau |
| Bộ nhớ động | Đọc/ghi bộ nhớ ngoài | Memory Networks |
| LM tiền huấn luyện | Pre-train → fine-tune | ELMo → BERT → GPT |

### Ba kiểu RNN (theo chiều input–output)

| Kiểu | Input → Output | Ví dụ |
|------|----------------|-------|
| **Many-to-one** | Cả câu → 1 nhãn | Phân loại cảm xúc |
| **One-to-many** | 1 vector → chuỗi từ | Sinh chú thích ảnh |
| **Many-to-many** | Chuỗi → chuỗi (có thể khác độ dài) | Dịch máy, gán nhãn POS |

### Seq2seq + attention

```mermaid
flowchart LR
  subgraph enc [Encoder RNN]
    x1[x1] --> h1[h1]
    x2[x2] --> h2[h2]
    x3[x3] --> h3[h3]
  end
  subgraph attn [Attention]
    h1 --> alpha[softmax]
    h2 --> alpha
    h3 --> alpha
    alpha --> context[c]
  end
  subgraph dec [Decoder RNN]
    context --> y1[y1]
    y1 --> y2[y2]
  end
```

- **Không attention:** decoder chỉ dùng $h_T$ cuối → mất thông tin câu dài.
- **Có attention:** $c_t = \sum_i \alpha_{ti} h_i$, $\sum_i \alpha_{ti} = 1$.

*Bài 1 không đi sâu huấn luyện RNN; phần này giúp đặt logistic regression trong bức tranh lớn.*

---

## 3. Hồi quy logistic

### Bài toán học có giám sát

**Một mẫu:** $(x, y)$, $x \in \mathbb{R}^{n_x}$, $y \in \{0, 1\}$.

**Tập huấn luyện:** $m$ cặp $\{(x^{(i)}, y^{(i)})\}_{i=1}^m$.

| Ký hiệu | Ý nghĩa |
|---------|---------|
| $n_x$ | Số đặc trưng (kích thước từ vựng / vector) |
| $m$ | Số mẫu huấn luyện |
| $M_{test}$ | Số mẫu kiểm tra |

**Ma trận (quy ước môn học):**

$$X = \underbrace{[x^{(1)}\ x^{(2)}\ \cdots\ x^{(m)}]}_{n_x \times m}, \quad Y = \underbrace{[y^{(1)}\ \cdots\ y^{(m)}]}_{1 \times m}$$

- Mỗi mẫu = **một cột** của $X$ (không xếp theo hàng).
- NumPy: `X.shape == (n_x, m)`, `Y.shape == (1, m)`, `w.shape == (n_x, 1)`.

### Mô hình & hàm sigmoid

**Mục tiêu:** $\hat{y} = P(y{=}1 \mid x) \in [0,1]$.

$$z = w^T x + b, \qquad \hat{y} = a = \sigma(z) = \frac{1}{1 + e^{-z}}$$

| $z$ | $\sigma(z)$ | Ý nghĩa |
|-----|-------------|---------|
| $z \gg 0$ | → 1 | Rất chắc lớp 1 |
| $z = 0$ | 0,5 | Không chắc |
| $z \ll 0$ | → 0 | Rất chắc lớp 0 |

**Đạo hàm sigmoid** (dùng khi chứng minh $dz$):

$$\sigma'(z) = \sigma(z)\big(1 - \sigma(z)\big) = a(1-a)$$

**Quy tắc dự đoán:** lớp 1 nếu $\hat{y} \ge 0{,}5$ ⟺ $z \ge 0$.

**Ký hiệu gộp bias:** $x_0 = 1$, $\theta = [b;\, w] \in \mathbb{R}^{n_x+1}$, $\hat{y} = \sigma(\theta^T x)$.

### Vì sao không dùng MSE $(\hat{y} - y)^2$?

- Với sigmoid, hàm chi phí bình phương sai số trở thành **không lồi** (nhiều cực tiểu cục bộ).
- Gradient descent khó đảm bảo tìm **cực tiểu toàn cục**.
- **Cross-entropy nhị phân** + logistic → $J(w,b)$ **lồi** → một đáy (global minimum).

### Mất mát & chi phí

**Một mẫu:**

$$\mathcal{L}(a, y) = -\big[y \log a + (1-y)\log(1-a)\big], \quad a = \hat{y}$$

| $y$ | $\mathcal{L}$ rút gọn | Muốn $a$ |
|-----|----------------------|----------|
| 1 | $-\log a$ | → 1 (phạt nặng nếu $a \to 0$) |
| 0 | $-\log(1-a)$ | → 0 (phạt nặng nếu $a \to 1$) |

**Cả tập ($m$ mẫu):**

$$J(w,b) = \frac{1}{m}\sum_{i=1}^{m} \mathcal{L}(a^{(i)}, y^{(i)})$$

**Chuẩn hóa L2** (tránh $w$ quá lớn, đặc biệt với n-gram hiếm):

$$J \mathrel{+}= \frac{\lambda}{2m}\sum_j w_j^2 = \frac{\lambda}{2m}\|w\|_2^2$$

- Chỉ penalize **$w$**, **không** penalize **$b$**.
- $\lambda$ lớn → mô hình đơn giản hơn, có thể underfit.

### Gradient descent (hạ gradient)

**Mục tiêu:** tìm $w, b$ **tối thiểu** $J(w,b)$.

$$w := w - \alpha \frac{\partial J}{\partial w}, \qquad b := b - \alpha \frac{\partial J}{\partial b}$$

| Tham số | Ý nghĩa |
|---------|---------|
| $\alpha$ | Tốc độ học (learning rate); quá lớn → phân kỳ, quá nhỏ → học chậm |
| $\partial J / \partial w_j$ | Hướng tăng $J$ theo $w_j$; trừ đi để giảm $J$ |

Với $J$ lồi: điểm trên mặt cong $J(w,b)$ dần xuống **đáy toàn cục**.

### Lan truyền ngược — chuỗi tính toán (một mẫu)

Đồ thị: $x_j \to z \to a \to \mathcal{L}$.

| Bước | Công thức | Ghi chú |
|------|-----------|---------|
| $da$ | $\frac{\partial \mathcal{L}}{\partial a} = -\frac{y}{a} + \frac{1-y}{1-a}$ | Từ cross-entropy |
| $\sigma'(z)$ | $a(1-a)$ | Đạo hàm sigmoid |
| $dz$ | $da \cdot \sigma'(z)$ | Rút gọn → **$dz = a - y$** |
| $dw_j$ | $x_j \cdot dz$ | |
| $db$ | $dz$ | |

**Trung bình $m$ mẫu:** $\partial J / \partial w_j = \frac{1}{m}\sum_i x_j^{(i)}(a^{(i)} - y^{(i)})$, tương tự $b$.

**Với L2:** $\partial J / \partial w_j \mathrel{+}= \frac{\lambda}{m} w_j$.

### Đồ thị tính toán (computation graph)

1. **Tách** biểu thức phức tạp thành biến trung gian ($u$, $v$, …).
2. **Xuôi:** thay số → tính từng nút.
3. **Ngược:** $dJ/d\text{biến} = (dJ/d\text{con}) \times (d\text{con}/d\text{biến})$ (quy tắc chuỗi).

Ký hiệu code: `dvar` = $\partial J / \partial \text{var}$ (đạo hàm của **đầu ra cuối** theo biến đó).

### Vector hóa & kích thước

| Tensor | Kích thước | Ghi chú |
|--------|------------|---------|
| $X$ | $(n_x, m)$ | Mỗi cột = 1 mẫu |
| $w$ | $(n_x, 1)$ | |
| $b$ | scalar | Broadcast thành hàng $1 \times m$ khi cộng |
| $Z = w^T X + b$ | $(1, m)$ | |
| $A = \sigma(Z)$ | $(1, m)$ | Áp sigmoid từng phần tử |
| $Y$ | $(1, m)$ | |
| $dZ = A - Y$ | $(1, m)$ | |
| $dw = \frac{1}{m} X\, dZ^T$ | $(n_x, 1)$ | |
| $db = \frac{1}{m}\sum dZ$ | scalar | |

$$Z = w^T X + b, \quad A = \sigma(Z), \quad dZ = A - Y$$

$$dw = \frac{1}{m} X\, dZ^T, \quad db = \frac{1}{m}\,\text{np.sum}(dZ)$$

**Broadcast:** `b` (số) tự cộng vào mọi cột của $w^T X$ → tiết kiệm vòng lặp, chạy nhanh hơn trên NumPy.

### Phân loại văn bản — thực hành

1. **Tiền xử lý:** tách từ, chữ thường, bỏ stopword (tùy bài).
2. **Từ điển:** map thuật ngữ → chỉ số $j$.
3. **Vector hóa:** BoW / TF-IDF → $x^{(i)}$.
4. **Huấn luyện:** tối thiểu $J(w,b)$.
5. **Suy luận:** $\hat{y}$ mới, ngưỡng 0,5.

**$x$ thưa:** $z = \sum_{j: x_j \neq 0} w_j x_j + b$ — chỉ duyệt chỉ số khác 0.

### Siêu tham số thường chỉnh

| Tham số | Ảnh hưởng |
|---------|-----------|
| $\alpha$ | Tốc độ & ổn định hội tụ |
| số vòng lặp | Đủ để $J$ ổn định |
| $\lambda$ | Độ mạnh chuẩn hóa L2 |
| cách đặc trưng | BoW vs TF-IDF thay đổi $n_x$, chất lượng |
