# Language Model — Bài tập

---

## Công thức nền

Mô hình ngôn ngữ gán xác suất cho chuỗi từ $w_1,\ldots,w_T$:

$$P(w_1,\ldots,w_T) = \prod_{t=1}^{T} P(w_t \mid w_1,\ldots,w_{t-1})$$

Rút gọn ký hiệu: $P(w_t \mid w_{<t})$ với $w_{<1}=\emptyset$.

**Perplexity** (trên tập có $N$ token, loss trung bình mỗi token là $\bar{\mathcal{L}}$):

$$\text{PPL} = \exp(\bar{\mathcal{L}}) = 2^{\bar{\mathcal{L}}_2}$$

với $\bar{\mathcal{L}} = -\frac{1}{N}\sum_{t=1}^{N} \log P(w_t \mid w_{<t})$ (log tự nhiên cho $\exp$).

**Huấn luyện RNN-LM (một bước):** nhãn one-hot $y^{\langle t \rangle}$, dự đoán $\hat{y}^{\langle t \rangle}$ trên vocabulary:

$$\mathcal{L}^{\langle t \rangle} = -\sum_{v \in V} y_v^{\langle t \rangle} \log \hat{y}_v^{\langle t \rangle} = -\log \hat{y}^{\langle t \rangle}_{w_t}$$

---

## Ghi chú về file PDF gốc

File `exercise-language-model.pdf` hiện **không chứa đề hợp lệ** (nội dung placeholder). Phần dưới là **đề bài chuẩn hóa** theo nội dung Lecture 5 (RNN language modeling) và slide Transformer-based LM — dùng làm đề thay thế cho ôn tập.

---

## Đề bài

### Bài 1 — Xác suất chuỗi (chain rule)

Cho:

$$P(w_1)=0.4,\quad P(w_2|w_1)=0.5,\quad P(w_3|w_1,w_2)=0.25$$

Tính $P(w_1,w_2,w_3)$.

---

### Bài 2 — So sánh hai câu (speech recognition)

Mô hình ngôn ngữ cho:

$$P(\text{``The apple and pair salad''}) = 2.0 \times 10^{-8}$$
$$P(\text{``The apple and pear salad''}) = 5.0 \times 10^{-8}$$

Câu nào tự nhiên hơn theo LM? Giải thích ngắn.

---

### Bài 3 — Bigram (xấp xỉ)

Corpus nhỏ đã có:

| Cặp | Đếm |
|-----|-----|
| (the, cat) | 2 |
| (cat, sat) | 2 |
| (the, dog) | 1 |
| (dog, ran) | 1 |

Tổng số bigram = 6. Tính $P(\text{sat} \mid \text{cat})$ và $P(\text{ran} \mid \text{dog})$.

---

### Bài 4 — Loss một bước RNN-LM

Vocabulary $\{\text{cat}, \text{sat}, \text{on}\}$. Tại bước $t$, token thật là **sat**. Mô hình dự đoán:

$$\hat{y}^{\langle t \rangle} = [\text{cat}: 0.1,\ \text{sat}: 0.7,\ \text{on}: 0.2]$$

Tính $\mathcal{L}^{\langle t \rangle}$ (dùng $\ln$).

---

### Bài 5 — Perplexity trên 2 token

Hai token liên tiếp có:

$$P(w_1)=0.5,\quad P(w_2|w_1)=0.2$$

Tính perplexity trên 2 token (dùng $\ln$, công thức $\text{PPL}=\exp(\bar{\mathcal{L}})$).

---

## Lời giải

### Bài 1

$$P(w_1,w_2,w_3) = P(w_1)\,P(w_2|w_1)\,P(w_3|w_1,w_2)$$
$$= 0.4 \times 0.5 \times 0.25 = 0.05$$

**Đáp án:** $0.05$.

---

### Bài 2

So sánh xác suất do LM gán:

- *pair salad*: $2.0 \times 10^{-8}$
- *pear salad*: $5.0 \times 10^{-8}$

**pear** có xác suất cao hơn → câu *The apple and pear salad* **tự nhiên hơn** theo mô hình (phù hợp ngữ pháp/lexicon tiếng Anh).

**Đáp án:** câu có **pear**.

---

### Bài 3

Bigram ML estimate: $P(w_2|w_1) = \dfrac{\text{count}(w_1,w_2)}{\sum_{w'} \text{count}(w_1,w')}$.

**Với *cat*:** chỉ có (cat, sat) → count = 2, mẫu số = 2:

$$P(\text{sat}|\text{cat}) = \frac{2}{2} = 1$$

**Với *dog*:** chỉ có (dog, ran):

$$P(\text{ran}|\text{dog}) = \frac{1}{1} = 1$$

**Đáp án:** $P(\text{sat}|\text{cat})=1$, $P(\text{ran}|\text{dog})=1$ (corpus quá nhỏ → xấp xỉ cứng).

---

### Bài 4

Nhãn one-hot tại **sat** → chỉ thành phần $-\log \hat{y}_{\text{sat}}$:

$$\mathcal{L}^{\langle t \rangle} = -\ln(0.7) \approx 0.357$$

**Đáp án:** $\approx 0.357$.

---

### Bài 5

Loss trung bình 2 token:

$$\bar{\mathcal{L}} = -\frac{1}{2}\big[\ln P(w_1) + \ln P(w_2|w_1)\big]$$
$$= -\frac{1}{2}\big[\ln 0.5 + \ln 0.2\big]$$
$$= -\frac{1}{2}[-0.693 - 1.609] \approx 1.151$$

$$\text{PPL} = e^{1.151} \approx 3.16$$

**Đáp án:** $\bar{\mathcal{L}} \approx 1.151$, $\text{PPL} \approx 3.16$.

---

## Ôn thi nhanh

- Chuỗi: **nhân** xác suất có điều kiện, không cộng.
- Câu “đúng” hơn → $P(\text{câu})$ **lớn hơn** (nếu cùng độ dài tương đương).
- RNN-LM loss bước $t$: $-\log \hat{y}_{w_t}$.
- PPL càng thấp → mô hình càng tự tin đúng từ.

---

## Lỗi thường gặp

| Sai | Đúng |
|-----|------|
| $P(w_1,w_2)=P(w_1)+P(w_2)$ | Phải nhân theo chain rule |
| So sánh câu khác độ dài chỉ bằng $P$ tuyệt đối | Câu dài thường có $P$ nhỏ hơn; nên chuẩn hóa (per-token / perplexity) |
| Nhầm perplexity với cross-entropy tổng | PPL = $\exp$(loss trung bình **mỗi token**) |
| Loss LM dùng $(\hat{y}-y)^2$ | Dùng $-\log \hat{y}_{\text{token đúng}}$ |
