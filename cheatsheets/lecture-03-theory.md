# Lecture 3 — Lý thuyết

---

## 0. Mục tiêu bài học

Lecture 3 tập trung vào sentiment analysis với:

- **CNN cho NLP**: trích chọn n-gram features tự động.
- **RNN/LSTM**: nắm bắt phụ thuộc chuỗi.
- **Mô hình lai CNN + RNN**: kết hợp ưu điểm cục bộ và ngữ cảnh dài.

---

## 1. Nhắc nhanh về convolution

### Công thức kích thước output (1 chiều đơn giản)

Với input dài $n$, filter size $f$, padding $p$, stride $s$:

$$n_{\text{out}} = \frac{n + 2p - f}{s} + 1$$

Điều kiện: tử số chia hết cho $s$.

### Trực giác trong NLP

- Ảnh 2D dùng kernel quét theo 2 chiều.
- Câu dùng **ma trận từ** nên hay dùng convolution 1D theo trục từ.
- Mỗi filter học một kiểu mẫu ngữ nghĩa cục bộ (giống n-gram học được).

---

## 2. Câu thành ma trận embedding

Giả sử câu có $n$ từ, mỗi từ embedding chiều $k$:

$$x_i \in \mathbb{R}^k,\qquad
X = x_1 \oplus x_2 \oplus \cdots \oplus x_n \in \mathbb{R}^{n \times k}$$

Trong đó $\oplus$ là phép nối theo hàng.

Ý nghĩa:

- Mỗi hàng: vector từ.
- Mỗi cột: một chiều ngữ nghĩa.

---

## 3. CNN for sentence classification (Kim, 2014)

### Convolution trên cửa sổ từ

Với filter chiều cao $h$ (bao phủ $h$ từ), chiều rộng full embedding $k$:

$$W \in \mathbb{R}^{h \times k}$$

Tại vị trí $i$:

$$c_i = f(W \cdot X_{i:i+h-1} + b)$$

Thu được feature map:

$$c = [c_1, c_2, \ldots, c_{n-h+1}]$$

### Max-over-time pooling

Giữ giá trị mạnh nhất:

$$\hat{c} = \max\{c_1,\ldots,c_{n-h+1}\}$$

Với nhiều filter, ta thu vector đặc trưng gọn cho cả câu.

### Multi-filter widths

Dùng nhiều giá trị $h$ (ví dụ 3,4,5) để bắt mẫu ngắn-dài khác nhau.

---

## 4. Classification head

Sau convolution + pooling:

1. Nối các đặc trưng thành vector $z$.
2. Áp dropout để giảm overfitting.
3. Fully-connected + softmax cho nhãn cảm xúc.

$$\hat{y} = \text{softmax}(W_o z + b_o)$$

---

## 5. Hyperparameters thường gặp (Kim)

| Hạng mục | Giá trị tham khảo |
|----------|-------------------|
| Embedding dim $k$ | 300 (word2vec) |
| Filter widths $h$ | 3, 4, 5 |
| Feature maps / width | 100 |
| Dropout | 0.5 |
| Batch size | 50 |
| Optimizer | SGD/Adadelta (tùy setup) |

Ghi nhớ: đây là baseline tham khảo, không phải giá trị cố định cho mọi dataset.

---

## 6. Sentiment analysis: 3 mức

| Mức | Input | Output | Ví dụ |
|-----|-------|--------|-------|
| Document-level | toàn văn bản | 1 nhãn sentiment | review phim |
| Sentence-level | 1 câu | 1 nhãn sentiment | bình luận ngắn |
| Aspect-level (ABSA) | câu + khía cạnh | sentiment từng aspect | camera tốt, pin kém |

ABSA quan trọng trong thực tế sản phẩm vì 1 câu có thể chứa cả tích cực và tiêu cực tùy khía cạnh.

---

## 7. CNN + RNN/LSTM hybrid

Ý tưởng:

- CNN: bắt tín hiệu cục bộ mạnh (cụm từ, mẫu n-gram).
- LSTM: tổng hợp theo trục thời gian để giữ ngữ cảnh xa.

```mermaid
flowchart LR
  text[Câu đầu vào] --> emb[Embedding]
  emb --> cnn[CNN nhiều filter]
  cnn --> pool[Max pooling]
  pool --> lstm[LSTM]
  lstm --> fc[Fully connected]
  fc --> out[Softmax<br/>POS/NEG/NEU]
```

Khi có ontology/tri thức miền, có thể ghép thêm nhánh feature thủ công để hỗ trợ dự đoán.

---

## 8. So sánh nhanh ML vs DL cho sentiment

| Hướng | Đặc trưng | Ưu | Hạn chế |
|-------|-----------|----|---------|
| ML cổ điển | BoW, TF-IDF, n-gram thủ công | dễ hiểu, nhẹ | khó bắt ngữ nghĩa sâu |
| DL (CNN/RNN) | embedding học được + tầng ẩn | chất lượng tốt hơn trên dữ liệu lớn | cần tài nguyên và tuning |

---

## 9. Liên kết với Lecture 2

- Lecture 2 cung cấp embedding + tư duy mạng sâu.
- Lecture 3 dùng embedding làm input cho CNN/RNN.
- Lecture 4 (khi có PDF hợp lệ) sẽ mở rộng thêm theo nội dung chính thức.

---

## Ôn thi nhanh

- Conv output: $\frac{n+2p-f}{s}+1$.
- Kim CNN: conv theo cửa sổ từ + max-over-time.
- Mỗi filter width tương ứng một loại n-gram học được.
- ABSA: dự đoán sentiment theo từng aspect, không chỉ toàn câu.

---

## Lỗi thường gặp

| Sai | Đúng |
|-----|------|
| Nhầm chiều filter là $k \times h$ | Theo biểu diễn câu thường dùng $h \times k$ |
| Quên pooling nên vector đầu ra dài biến thiên | Dùng max-over-time để cố định kích thước |
| Chỉ đánh giá sentiment toàn câu | Bổ sung aspect-level khi bài yêu cầu |
| Chọn stride/padding làm output không nguyên | Kiểm tra công thức kích thước trước |
