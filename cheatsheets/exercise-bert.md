# BERT Exercise — Detailed Solution

---

## Đề trích được

Cho 3 câu tiếng Việt:

1. Tôi thích bạn
2. Tôi ghét bạn
3. Tôi vừa thích vừa ghét

Có các ma trận:

- $W_Q$ (4x3)
- $W_K$ (4x3)
- $W_V$ (4x3)

Yêu cầu: “Cho biết vector embedding của chữ ‘Tôi’ trong 3 câu trên.”

## Cách giải chi tiết (theo giả định rõ ràng)

Do `WE` không hiển thị trong PDF, ta dùng giả định tối thiểu nhất để vẫn giải được:

- 4 token trong từ điển được map one-hot theo thứ tự:  
  `Tôi, thích, ghét, bạn`.
- Bài dùng 1-head scaled dot-product attention với $d_k=3$.

### Bước 1: projection cho token “Tôi”

Với $x_{toi}=[1,0,0,0]$:

$$q_{toi}=x_{toi}W_Q=[0.76,\ 0.37,\ 0.47]$$
$$k_{toi}=x_{toi}W_K=[0.45,\ 0.54,\ 0.22]$$
$$v_{toi}=x_{toi}W_V=[0.50,\ 0.40,\ 0.42]$$

### Bước 2: câu 1 — “Tôi thích bạn”

Xây $Q,K,V$ cho 3 token `[Tôi, thích, bạn]`, rồi:

$$A=\text{softmax}\left(\frac{QK^T}{\sqrt{3}}\right),\quad H=AV$$

Hàng attention của “Tôi”:

$$A_{\text{Tôi},:}\approx[0.316128,\ 0.333952,\ 0.349920]$$

Embedding contextual của “Tôi”:

$$H_{\text{Tôi}}^{(S1)}\approx[0.548204,\ 0.506732,\ 0.417431]$$

### Bước 3: câu 2 — “Tôi ghét bạn”

Token `[Tôi, ghét, bạn]`:

$$A_{\text{Tôi},:}\approx[0.298426,\ 0.371250,\ 0.330325]$$

$$H_{\text{Tôi}}^{(S2)}\approx[0.428323,\ 0.635671,\ 0.175267]$$

### Câu 3 — “Tôi vừa thích vừa ghét”

Thiếu embedding của token “vừa” trong phần trích xuất PDF, nên không thể chốt số cuối nếu không bổ sung hàng WE tương ứng.

> Khi có vector của “vừa”, áp dụng y hệt 2 bước trên để lấy $H_{\text{Tôi}}^{(S3)}$.

---

## Đáp án nhanh

- `Tôi` (S1) ≈ **[0.548204, 0.506732, 0.417431]**
- `Tôi` (S2) ≈ **[0.428323, 0.635671, 0.175267]**
- S3 thiếu embedding token `vừa` trong dữ liệu trích xuất

---

## Exam Checklist

- Xác nhận đúng **đề và block ma trận** trước khi tính.
- Kiểm tra **shape** từng phép nhân ma trận (tránh lệch chiều).
- Ghi rõ công thức dùng trước khi thay số (`tanh`, `softmax`, `cross-entropy`).
- Khi tính `softmax`, nên trừ `max(logits)` để ổn định số.
- Loss luôn lấy theo **nhãn thật**: `-ln(p_y)`.
- Làm tròn kết quả cuối cùng 4-6 chữ số thập phân và ghi đơn vị/ý nghĩa.
