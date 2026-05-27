# Lecture 4 — Lý thuyết

---

## 0. Chủ đề chính

Lecture 4 tập trung vào **Pre-trained Language Models** với trọng tâm là **BERT**:

- Bối cảnh thực tế: dữ liệu thô rất lớn, dữ liệu gán nhãn ít và đắt.
- Tiền huấn luyện mô hình ngôn ngữ trên corpus lớn.
- Fine-tune cho từng tác vụ downstream (classification, NER, QA, ...).

Agenda tổng quát: GPT/OpenAI GPT, kiến trúc language model, Transformer, BERT, thực nghiệm và kết luận.

---

## 1. Bối cảnh: huge unlabeled, few labeled

Trong hệ thống thực tế:

- Dễ thu thập dữ liệu văn bản thô (chat logs, documents, queries).
- Khó thu thập nhãn chất lượng cao vì cần chuyên gia.

Hệ quả: thay vì huấn luyện từ đầu cho từng task, ta:

1. **Pre-train** trên dữ liệu không nhãn.
2. **Fine-tune** với tập nhãn nhỏ cho task cụ thể.

---

## 2. Hai chiến lược dùng pre-trained representations

| Chiến lược | Ý tưởng | Ví dụ lịch sử |
|------------|--------|---------------|
| Feature-based | Dùng biểu diễn tiền huấn luyện như đặc trưng đầu vào cho mô hình task | ELMo |
| Fine-tuning | Thêm task head nhỏ và tune lại gần như toàn bộ mô hình | OpenAI GPT, ULMFiT, BERT |

Lecture 4 nhấn mạnh hướng fine-tuning với BERT.

---

## 3. Hạn chế kỹ thuật cũ và động cơ BERT

Các mô hình trước BERT thường **unidirectional** hoặc ghép 2 hướng chưa thật sự đồng huấn luyện hai chiều.

- GPT (đời đầu): left-to-right.
- ELMo: ghép forward + backward LM.

Hạn chế: biểu diễn token chưa khai thác đầy đủ ngữ cảnh hai phía trong cùng objective.

**Giải pháp BERT:** deep **bidirectional Transformer encoder** với pre-training objective mới.

---

## 4. BERT: ý tưởng cốt lõi

### 4.1 Masked Language Model (MLM)

- Mask ngẫu nhiên một phần token (thường 15%).
- Mô hình dự đoán token gốc dựa vào ngữ cảnh trái + phải.

Chiến lược thay token trong tập được chọn:

- 80% thay bằng `[MASK]`
- 10% thay bằng token ngẫu nhiên
- 10% giữ nguyên

Mục tiêu huấn luyện MLM:

$$\mathcal{L}_{MLM} = -\sum_{t \in M}\log P(x_t \mid x_{\setminus M})$$

với $M$ là tập vị trí bị chọn để dự đoán.

### 4.2 Next Sentence Prediction (NSP)

- Input gồm câu A và B.
- Dự đoán B có phải câu tiếp theo thực sự của A hay không.

Mục tiêu:

$$\mathcal{L}_{NSP} = -\big[y\log p + (1-y)\log(1-p)\big]$$

Tổng loss pre-training:

$$\mathcal{L} = \mathcal{L}_{MLM} + \mathcal{L}_{NSP}$$

---

## 5. Kiến trúc BERT và Transformer encoder

### 5.1 Thành phần Transformer encoder

Mỗi block gồm:

1. Multi-head self-attention
2. Add & LayerNorm
3. Position-wise feed-forward
4. Add & LayerNorm

Self-attention chuẩn:

$$\text{Attention}(Q,K,V)=\text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

### 5.2 Kích thước mô hình BERT

| Mô hình | Số layer $L$ | Hidden $H$ | Heads $A$ | Tham số |
|--------|---------------|------------|-----------|---------|
| BERTBASE | 12 | 768 | 12 | ~110M |
| BERTLARGE | 24 | 1024 | 16 | ~340M |

---

## 6. Input representation trong BERT

Một token vào encoder là tổng của ba embedding:

$$E = E_{\text{token}} + E_{\text{segment}} + E_{\text{position}}$$

| Thành phần | Vai trò |
|------------|---------|
| Token embeddings | biểu diễn WordPiece token |
| Segment embeddings | phân biệt câu A/B |
| Position embeddings | giữ thứ tự vị trí trong chuỗi |

Token đặc biệt hay dùng:

- `[CLS]` ở đầu chuỗi (đại diện mức câu/chuỗi)
- `[SEP]` ngăn cách câu

---

## 7. Quy trình pre-training

Dữ liệu phổ biến trong paper gốc:

- BooksCorpus (~800M words)
- English Wikipedia (~2,500M words)

Quy trình:

1. Tạo cặp chuỗi A/B.
2. Áp dụng quy tắc mask token cho MLM.
3. Huấn luyện đồng thời MLM + NSP trên corpus lớn.

---

## 8. Fine-tuning cho downstream tasks

Nguyên tắc:

- Gắn task head nhỏ lên BERT.
- Fine-tune end-to-end toàn bộ tham số (hoặc gần như toàn bộ).
- Chỉ đổi head theo task.

Ví dụ:

| Task | Đại diện đầu ra | Head |
|------|------------------|------|
| Sentence classification | vector `[CLS]` | FC + softmax |
| NER/POS tagging | vector từng token | token-level classifier |
| Pair classification | `[CLS]` + sequence pair | FC + softmax |

---

## 9. Đánh giá và thông điệp chính

BERT lập SOTA trên nhiều benchmark (ví dụ GLUE và các task NLP chuẩn thời điểm công bố), cho thấy:

- Bidirectional pre-training rất hiệu quả.
- Fine-tuning đơn giản nhưng mạnh cho nhiều nhiệm vụ.

Thông điệp cốt lõi của Lecture 4:

- Pre-training + fine-tuning là quy trình nền tảng của NLP hiện đại.

---

## 10. Ứng dụng cho tiếng Việt

- Có các mô hình multilingual BERT hỗ trợ tiếng Việt.
- Cần chú ý tokenization/subword theo đúng bộ tokenizer của checkpoint.
- Domain mismatch (dữ liệu huấn luyện khác miền nghiệp vụ) có thể làm giảm chất lượng, cần fine-tune dữ liệu nội bộ.

---

## Liên kết Lecture 1 → 4

```mermaid
flowchart LR
  l1[Lecture 1<br/>TF-IDF + Logistic] --> l2[Lecture 2<br/>DNN + Embedding]
  l2 --> l3[Lecture 3<br/>CNN/RNN Sentiment]
  l3 --> l4[Lecture 4<br/>Pre-trained LM / BERT]
```

---

## Ôn thi nhanh

- BERT là **bidirectional Transformer encoder**.
- Pre-training objective: **MLM + NSP**.
- Input embedding = token + segment + position.
- Fine-tuning: thêm head theo task và train end-to-end.

---

## Lỗi thường gặp

| Sai | Đúng |
|-----|------|
| Nghĩ BERT là encoder-decoder đầy đủ | BERT dùng **encoder-only** |
| Nhầm MLM là dự đoán mọi token | Chỉ dự đoán token thuộc tập được chọn mask |
| Dùng tokenizer tùy ý với checkpoint BERT | Phải dùng đúng tokenizer đi kèm model |
| Fine-tune chỉ mỗi head trong mọi trường hợp | Thực tế thường fine-tune toàn mô hình + head |
