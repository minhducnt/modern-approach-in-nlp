# Lecture 4 — Bài tập

---

## Phần A — Khái niệm pre-training

### Bài 1 — Chọn chiến lược phù hợp

**Đề:** Phân loại các mô tả sau vào `Feature-based` hay `Fine-tuning`.

1. Dùng vector từ mô hình đã huấn luyện trước làm input cho classifier riêng.
2. Gắn head phân loại lên BERT và cập nhật lại tham số BERT theo task.
3. Trích embedding cố định, không cập nhật backbone.

**Đáp án:**

| Mô tả | Chiến lược |
|------|------------|
| 1 | Feature-based |
| 2 | Fine-tuning |
| 3 | Feature-based |

---

### Bài 2 — Vì sao cần pre-training?

**Đề:** Nêu 2 lý do khiến pre-training phù hợp trong môi trường “huge data, few labeled”.

**Gợi ý lời giải:**

1. Dữ liệu không nhãn nhiều nên học biểu diễn ngôn ngữ tổng quát rẻ hơn.
2. Fine-tune với tập nhãn nhỏ giúp giảm chi phí gán nhãn và cải thiện chất lượng.

---

## Phần B — MLM, NSP và xác suất

### Bài 3 — Tính tỉ lệ token trong MLM

**Đề:** Một câu có 20 token. BERT chọn 15% token để dự đoán.

Trong số token được chọn:

- 80% thay `[MASK]`
- 10% thay token ngẫu nhiên
- 10% giữ nguyên

Tính số token theo từng nhóm (kỳ vọng).

**Cách giải:**

1. Số token được chọn: $20 \times 0.15 = 3$ token.
2. Chia theo quy tắc:
   - `[MASK]`: $3 \times 0.8 = 2.4$
   - random: $3 \times 0.1 = 0.3$
   - unchanged: $3 \times 0.1 = 0.3$

**Đáp án:** kỳ vọng lần lượt là 2.4, 0.3, 0.3 token (thực tế làm tròn theo batch).

---

### Bài 4 — Loss NSP cho một mẫu

**Đề:** Với bài toán NSP nhị phân, mẫu có nhãn $y=1$ (B là câu kế tiếp thật), mô hình dự đoán $p=0.9$.

Tính:

$$\mathcal{L}_{NSP} = -\big[y\log p + (1-y)\log(1-p)\big]$$

**Cách giải:**

$$\mathcal{L}_{NSP} = -\log(0.9) \approx 0.105$$

**Đáp án:** $\mathcal{L}_{NSP}\approx 0.105$.

---

### Bài 5 — Tổng loss pre-training

**Đề:** Giả sử trên một batch:

$$\mathcal{L}_{MLM}=1.20,\qquad \mathcal{L}_{NSP}=0.35$$

Tính tổng loss.

**Đáp án:**

$$\mathcal{L}=1.20+0.35=1.55$$

---

## Phần C — Attention và kiến trúc

### Bài 6 — Kích thước attention map

**Đề:** Một câu có độ dài $n=8$. Với self-attention 1 head, ma trận attention có kích thước bao nhiêu?

**Cách giải:** mỗi token attends tất cả token còn lại (kể cả chính nó), nên:

$$\text{AttnMap} \in \mathbb{R}^{8 \times 8}$$

**Đáp án:** $8 \times 8$.

---

### Bài 7 — Điền thông số BERT

**Đề:** Điền bảng cho BERTBASE và BERTLARGE.

**Đáp án:**

| Model | $L$ | $H$ | $A$ | Params |
|------|----:|----:|----:|-------:|
| BERTBASE | 12 | 768 | 12 | ~110M |
| BERTLARGE | 24 | 1024 | 16 | ~340M |

---

## Phần D — Fine-tuning task thực tế

### Bài 8 — Chọn head theo tác vụ

**Đề:** Ghép tác vụ với đầu ra phù hợp.

| Tác vụ | A. token-level | B. `[CLS]` |
|--------|----------------|------------|
| Sentiment classification | ? | ? |
| NER tagging | ? | ? |

**Đáp án:**

- Sentiment classification → **B (`[CLS]`)**
- NER tagging → **A (token-level)**

---

### Bài 9 — Thiết kế pipeline BERT cho phân loại câu

**Đề:** Sắp xếp các bước sau theo đúng thứ tự:

- Softmax
- Tokenize (WordPiece)
- Lấy hidden vector `[CLS]`
- BERT encoder
- Linear head

**Đáp án:**

1. Tokenize (WordPiece)
2. BERT encoder
3. Lấy hidden vector `[CLS]`
4. Linear head
5. Softmax

---

## Phần E — Ứng dụng tiếng Việt

### Bài 10 — Nhận diện rủi ro triển khai

**Đề:** Nêu 2 lỗi phổ biến khi fine-tune BERT multilingual cho tiếng Việt.

**Gợi ý đáp án:**

1. Dùng tokenizer không khớp checkpoint.
2. Dữ liệu fine-tune khác miền lớn so với dữ liệu pre-train (domain shift).

---

## Ôn thi nhanh

- MLM: dự đoán token bị chọn mask từ ngữ cảnh 2 chiều.
- NSP: dự đoán quan hệ câu A-B.
- BERT input: token + segment + position.
- Fine-tune: thay head theo task, giữ backbone BERT và cập nhật tham số.

---

## Lỗi thường gặp

| Sai | Đúng |
|-----|------|
| Coi NSP là bắt buộc trong mọi biến thể BERT hiện đại | Bài gốc có NSP; một số biến thể sau thay/loại bỏ |
| Dùng `[CLS]` cho mọi bài toán token-level | Token-level dùng hidden từng token |
| Không quan tâm max sequence length | Phải cấu hình đúng để tránh cắt mất ngữ cảnh |
| Đánh giá trên train set rồi kết luận | Cần dev/test chuẩn (ví dụ GLUE-style setup) |
