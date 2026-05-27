# Lecture 2 — Lý thuyết

---

## 0. Bức tranh tổng quát

Lecture 1 dùng TF-IDF + logistic regression cho phân loại nhị phân. Lecture 2 mở rộng theo 2 hướng:

- **Mô hình sâu**: học biểu diễn phi tuyến tốt hơn logistic 1 lớp.
- **Biểu diễn từ dense**: word embedding thay cho vector thưa.

Luồng ý tưởng: neural network cơ bản → deep network notation → word embedding (CBOW/Skip-gram) → doc vector kết hợp TF-IDF.

---

## 1. Neural network cho phân loại

### Một neuron

$$z = w^T x + b, \qquad a = g(z)$$

| Ký hiệu | Ý nghĩa |
|---------|---------|
| $x \in \mathbb{R}^{n_x}$ | vector đặc trưng đầu vào |
| $w \in \mathbb{R}^{n_x}$ | trọng số |
| $b \in \mathbb{R}$ | bias |
| $g(\cdot)$ | activation (sigmoid, tanh, ReLU, ...) |
| $a$ | đầu ra neuron |

### Vì sao cần nhiều lớp?

- Bài toán tuyến tính (AND) có thể giải bằng 1 lớp.
- Bài toán phi tuyến (XOR) cần nhiều lớp ẩn để tạo biên quyết định phức tạp.
- Mạng sâu học đặc trưng theo tầng: thấp → trung bình → cao.

---

## 2. Activation functions

| Hàm | Công thức | Miền giá trị | Ghi chú |
|-----|-----------|--------------|---------|
| Sigmoid | $\sigma(z)=\frac{1}{1+e^{-z}}$ | $(0,1)$ | Dùng output nhị phân |
| Tanh | $\tanh(z)$ | $(-1,1)$ | Zero-centered |
| ReLU | $\max(0,z)$ | $[0,\infty)$ | Huấn luyện nhanh, phổ biến |
| Leaky ReLU | $\max(\beta z, z)$ | $(-\infty,\infty)$ | Giảm chết ReLU |

Đạo hàm hay dùng:

$$\sigma'(z) = \sigma(z)(1-\sigma(z)), \quad \frac{d}{dz}\tanh(z) = 1-\tanh^2(z)$$

---

## 3. Ký hiệu deep neural network

### Lan truyền xuôi

Với lớp $l=1,\ldots,L$:

$$a^{[0]} = x$$
$$z^{[l]} = W^{[l]}a^{[l-1]} + b^{[l]}$$
$$a^{[l]} = g^{[l]}(z^{[l]})$$

Với phân loại nhị phân, lớp cuối thường:

$$\hat{y} = a^{[L]} = \sigma(z^{[L]})$$

### Kích thước tensor

Giả sử lớp $l$ có $n^{[l]}$ units:

| Tensor | Shape |
|--------|-------|
| $W^{[l]}$ | $(n^{[l]}, n^{[l-1]})$ |
| $b^{[l]}$ | $(n^{[l]}, 1)$ |
| $a^{[l]}$ (1 mẫu) | $(n^{[l]}, 1)$ |

Với mini-batch $m$ mẫu:

| Tensor | Shape |
|--------|-------|
| $A^{[l-1]}$ | $(n^{[l-1]}, m)$ |
| $Z^{[l]} = W^{[l]}A^{[l-1]} + b^{[l]}$ | $(n^{[l]}, m)$ |
| $A^{[l]}$ | $(n^{[l]}, m)$ |

---

## 4. Backpropagation (mức tóm tắt)

Mục tiêu:

$$J = \frac{1}{m}\sum_{i=1}^m \mathcal{L}(\hat{y}^{(i)}, y^{(i)})$$

Lan truyền ngược theo lớp:

$$dZ^{[l]} = dA^{[l]} \odot g'^{[l]}(Z^{[l]})$$
$$dW^{[l]} = \frac{1}{m} dZ^{[l]} (A^{[l-1]})^T$$
$$db^{[l]} = \frac{1}{m}\sum dZ^{[l]}$$
$$dA^{[l-1]} = (W^{[l]})^T dZ^{[l]}$$

Cập nhật tham số:

$$W^{[l]} := W^{[l]} - \alpha dW^{[l]}, \qquad b^{[l]} := b^{[l]} - \alpha db^{[l]}$$

---

## 5. Hyperparameters quan trọng

| Tham số | Vai trò |
|---------|---------|
| $\alpha$ | tốc độ học |
| số lớp $L$ | độ sâu mô hình |
| $n^{[l]}$ | số units mỗi lớp |
| batch size | ổn định / tốc độ |
| epoch | số lượt quét dữ liệu |

Nguyên tắc nhanh:

- $\alpha$ quá lớn → dao động/phân kỳ.
- Mạng quá nông → underfit; quá sâu (không regularize) → overfit.

---

## 6. Biểu diễn từ: từ sparse sang dense

### Hạn chế cách cũ

- One-hot / BoW / TF-IDF là vector thưa, chiều lớn.
- Không thể hiện tốt quan hệ ngữ nghĩa giữa các từ gần nghĩa.

### Ý tưởng embedding

Học ánh xạ:

$$\text{word} \longrightarrow \mathbf{v}_w \in \mathbb{R}^{d}, \quad d \ll |V|$$

Hai từ có ngữ cảnh giống nhau sẽ có vector gần nhau trong không gian embedding.

---

## 7. Word2Vec: CBOW và Skip-gram

| Mô hình | Input | Output | Dùng khi |
|---------|-------|--------|----------|
| CBOW | các từ ngữ cảnh | từ trung tâm | nhanh, ổn cho dữ liệu vừa |
| Skip-gram | từ trung tâm | các từ ngữ cảnh | tốt cho từ hiếm |

### Kiến trúc CBOW (khái niệm)

1. Mỗi từ ngữ cảnh mã hóa one-hot.
2. Qua ma trận embedding $W \in \mathbb{R}^{|V| \times d}$ lấy vector dense.
3. Lấy trung bình (hoặc tổng) vector ngữ cảnh:

$$h = \frac{1}{C}\sum_{j=1}^{C} v_{w_j}$$

4. Chiếu ra vocab bằng $W' \in \mathbb{R}^{d \times |V|}$, rồi softmax:

$$u = (W')^T h, \qquad \hat{y}_i = \frac{e^{u_i}}{\sum_{k=1}^{|V|} e^{u_k}}$$

5. Từ vector thường lấy từ hàng tương ứng trong $W$ (hoặc cột của $W'$ tùy quy ước).

---

## 8. AutoEncoder và stacked AutoEncoder

### AutoEncoder cơ bản

Mục tiêu tái tạo input:

$$h = f_{\text{enc}}(x), \qquad \hat{x} = f_{\text{dec}}(h)$$

Hàm mất mát:

$$J = \|x - \hat{x}\|^2 \quad \text{(hoặc BCE tùy dữ liệu)}$$

Trực giác: ép mô hình đi qua không gian latent nhỏ hơn để học đặc trưng nén.

### Stacked AutoEncoder

- Xếp nhiều AE theo tầng.
- Dùng biểu diễn tầng trước làm đầu vào tầng sau.
- Có thể pretrain rồi fine-tune cho tác vụ phân loại.

---

## 9. Doc vector kết hợp TF-IDF + embedding

Một cách tổng hợp từ slide cuối:

$$d_i = \text{tfidf}_i \cdot W_i$$
$$\text{DocVect} = \frac{1}{T}\sum_{i=1}^{T} d_i$$

Trong đó:

- $W_i$: embedding của thuật ngữ thứ $i$.
- $\text{tfidf}_i$: trọng số tầm quan trọng từ Lecture 1.

Ý nghĩa: vẫn giữ thông tin “quan trọng trong tài liệu” (TF-IDF) nhưng có thêm ngữ nghĩa dense (embedding).

---

## 10. Liên kết Lecture 1 → 2 → 3

```mermaid
flowchart LR
  l1[Lecture 1<br/>TF-IDF + Logistic] --> l2a[Lecture 2<br/>DNN + Embedding]
  l2a --> l2b[CBOW/Skip-gram]
  l2b --> l2c[Doc vector]
  l2c --> l3[Lecture 3<br/>CNN/RNN sentiment]
```

---

## Ôn thi nhanh

- Deep NN: $a^{[0]}=x \to z^{[l]} \to a^{[l]} \to \hat{y}$.
- Kích thước: $W^{[l]}=(n^{[l]}, n^{[l-1]})$.
- CBOW: ngữ cảnh $\to$ hidden trung bình $\to$ softmax từ trung tâm.
- Embedding + TF-IDF: tăng sức biểu diễn tài liệu so với BoW thuần.

---

## Lỗi thường gặp

| Sai | Đúng |
|-----|------|
| Nhầm shape $W^{[l]}$ thành $(n^{[l-1]}, n^{[l]})$ | $(n^{[l]}, n^{[l-1]})$ |
| Dùng sigmoid cho mọi hidden layer | Ưu tiên ReLU/tanh ở hidden, sigmoid/softmax ở output |
| Quên trung bình vector ngữ cảnh trong CBOW | Dùng tổng hoặc trung bình nhất quán |
| Nhầm CBOW và Skip-gram | CBOW dự đoán từ trung tâm; Skip-gram dự đoán ngữ cảnh |
