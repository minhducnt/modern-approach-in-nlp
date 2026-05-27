# Lecture 3 — Bài tập

---

## Phần A — Convolution cơ bản

### Bài 1 — Tính kích thước output conv

**Đề:** Input dài $n=10$, filter $f=3$, padding $p=1$, stride $s=1$. Tính $n_{out}$.

**Cách giải:**

$$n_{out} = \frac{n + 2p - f}{s} + 1
= \frac{10 + 2\cdot1 - 3}{1} + 1
= 10$$

**Đáp án:** $n_{out}=10$.

---

### Bài 2 — Conv 1D không padding

**Đề:** Dãy đầu vào:

$$x=[1,2,0,1,3],\quad w=[1,-1],\quad b=0$$

Dùng stride 1, activation identity. Tính feature map.

**Cách giải:**

Vì $n=5$, $f=2$, $p=0$, $s=1$:

$$n_{out} = 5-2+1 = 4$$

Từng vị trí:

$$c_1 = 1\cdot1 + 2\cdot(-1) = -1$$
$$c_2 = 2\cdot1 + 0\cdot(-1) = 2$$
$$c_3 = 0\cdot1 + 1\cdot(-1) = -1$$
$$c_4 = 1\cdot1 + 3\cdot(-1) = -2$$

**Đáp án:** feature map $c=[-1,2,-1,-2]$.

---

## Phần B — CNN cho câu (Kim)

### Bài 3 — Kích thước feature map từ câu

**Đề:** Câu có $n=7$ từ, filter height $h=3$, stride 1, không padding. Hỏi mỗi filter tạo bao nhiêu phần tử trước pooling?

**Cách giải:**

$$n_{out}=n-h+1 = 7-3+1 = 5$$

**Đáp án:** mỗi filter tạo 5 giá trị.

---

### Bài 4 — Max-over-time pooling

**Đề:** Feature map của một filter:

$$c=[0.2,\ -0.4,\ 1.5,\ 0.9,\ 0.1]$$

Tính pooled feature.

**Cách giải:**

$$\hat{c}=\max(c)=1.5$$

**Đáp án:** $\hat{c}=1.5$.

---

### Bài 5 — Điền hyperparameters Kim (slide 41)

**Đề:** Điền các giá trị tham khảo cho mô hình CNN câu.

**Đáp án:**

| Thành phần | Giá trị tham khảo |
|------------|-------------------|
| Embedding dim | 300 |
| Filter widths | 3,4,5 |
| Feature maps mỗi width | 100 |
| Dropout | 0.5 |
| Batch size | 50 |

---

## Phần C — Sentiment và ABSA

### Bài 6 — Gán sentiment theo aspect

**Đề:** Câu: “Thiết kế đẹp nhưng camera chụp đêm kém.”

Gán sentiment cho 2 aspect:

- design
- camera

**Cách giải:**

- Cụm “thiết kế đẹp” thể hiện tích cực cho design.
- Cụm “camera ... kém” thể hiện tiêu cực cho camera.

**Đáp án:**

| Aspect | Sentiment |
|--------|-----------|
| design | POS |
| camera | NEG |

---

### Bài 7 — Mô hình nào phù hợp?

**Đề:** Chọn mức sentiment phù hợp cho từng bài toán:

1. Dự đoán review phim là tích cực hay tiêu cực.
2. Dự đoán cảm xúc từng câu trong chat.
3. Dự đoán cảm xúc cho từng thuộc tính của điện thoại.

**Đáp án:**

| Bài toán | Mức phù hợp |
|----------|-------------|
| 1 | Document-level |
| 2 | Sentence-level |
| 3 | Aspect-level |

---

## Phần D — Mô hình lai CNN + LSTM

### Bài 8 — Sắp xếp pipeline đúng thứ tự

**Đề:** Các khối sau đang bị xáo trộn:

- Softmax
- Embedding
- LSTM
- CNN
- Max pooling

Sắp xếp thành pipeline hợp lý cho sentiment 3 lớp.

**Đáp án:**

1. Embedding
2. CNN
3. Max pooling
4. LSTM
5. Softmax

---

## Ôn thi nhanh

- Bài conv số học: luôn kiểm tra công thức output size trước.
- Kim CNN: conv theo n-gram + max-over-time + FC.
- ABSA: có thể nhiều sentiment trong cùng một câu nếu khác aspect.
- CNN + LSTM: CNN bắt cụm cục bộ, LSTM gom ngữ cảnh chuỗi.

---

## Lỗi thường gặp

| Sai | Đúng |
|-----|------|
| Tính $n_{out}$ thiếu $+1$ | $\frac{n+2p-f}{s}+1$ |
| Dùng cùng 1 nhãn cho mọi aspect | Mỗi aspect có nhãn riêng |
| Nhầm pooling là trung bình khi đề yêu cầu max | Đọc đúng “max-over-time” |
| Đảo thứ tự LSTM trước CNN trong pipeline Kim-hybrid | CNN/pool thường đi trước LSTM trong sơ đồ bài học |
