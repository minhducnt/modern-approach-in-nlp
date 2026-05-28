# Softmax Exercise — Detailed Solution

---

## Đề (viết lại)

Nhãn $L=\{1,2,3\}$. Hai mẫu:

$$X_1=[2,1],\quad X_2=[7,4],\quad y_1=y_2=2$$

Trọng số 3 neuron:

$$W_1=[0.2,0.7],\ W_2=[0.8,0.4],\ W_3=[0.3,0.3]$$

Yêu cầu:

1. Accuracy và loss của mô hình.
2. Vì sao không dùng sigmoid cho bài này?

### Công thức

- Logits:

$$z = WX,\quad W\in\mathbb{R}^{3\times 2}$$

- Softmax:

$$p_i=\frac{e^{z_i}}{\sum_j e^{z_j}}$$

- Predicted class: $\arg\max_i p_i$
- CE loss mẫu $n$: $\mathcal{L}^{(n)}=-\ln p_{y_n}^{(n)}$
- Average loss: $\frac{1}{N}\sum_n \mathcal{L}^{(n)}$
- Accuracy: số dự đoán đúng / tổng mẫu.

### Tính toán

- Mẫu 1:
  - $z=[1.1,\ 2.0,\ 0.9]$
  - $p=[0.233736,\ 0.574897,\ 0.191367]$
  - Dự đoán class 2 (đúng)
  - Loss $= -\ln(0.574897)=0.553564$

- Mẫu 2:
  - $z=[4.2,\ 7.2,\ 3.3]$
  - $p=[0.046529,\ 0.934554,\ 0.018917]$
  - Dự đoán class 2 (đúng)
  - Loss $= -\ln(0.934554)=0.067686$

- Kết quả:
  - Accuracy $=2/2=1.0$ (100%)
  - Avg loss $=(0.553564+0.067686)/2=0.310625$

### Câu 2 (sigmoid)

- Bài này là **multi-class single-label** (mỗi mẫu chỉ 1 lớp đúng) -> cần phân phối xác suất tổng bằng 1 -> softmax phù hợp.
- Sigmoid dùng tốt cho **binary** hoặc **multi-label** (một mẫu có thể đồng thời nhiều nhãn độc lập).
- Nếu dùng sigmoid (multi-label), loss phù hợp là BCE theo từng nhãn:

$$\mathcal{L}_{BCE}=-\sum_k\left[y_k\ln p_k+(1-y_k)\ln(1-p_k)\right]$$

---

## Đáp án nhanh

- Accuracy: **100% (2/2)**
- Average CE loss: **0.310625**
- Bài multi-class single-label nên dùng **softmax + cross-entropy**

---

## Exam Checklist

- Xác nhận đúng **đề và block ma trận** trước khi tính.
- Kiểm tra **shape** từng phép nhân ma trận (tránh lệch chiều).
- Ghi rõ công thức dùng trước khi thay số (`tanh`, `softmax`, `cross-entropy`).
- Khi tính `softmax`, nên trừ `max(logits)` để ổn định số.
- Loss luôn lấy theo **nhãn thật**: `-ln(p_y)`.
- Làm tròn kết quả cuối cùng 4-6 chữ số thập phân và ghi đơn vị/ý nghĩa.
