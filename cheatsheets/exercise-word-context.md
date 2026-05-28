# WordContext Exercise — Detailed Solution

---

## Đề (viết lại)

Ba câu:

- S1: I love you
- S2: I hate you
- S3: I both love and hate you

Window context = 1.

Yêu cầu:

1. Liệt kê tập context của từng từ.
2. Dùng Jaccard tính khoảng cách giữa các từ.

### Công thức

- Context set $C(w)$: các từ đứng kề trái/phải trong tất cả câu.
- Jaccard similarity:

$$J(a,b)=\frac{|C(a)\cap C(b)|}{|C(a)\cup C(b)|}$$

- Jaccard distance:

$$D(a,b)=1-J(a,b)$$

### Tập context (từ dữ liệu đề)

- $C(I)=\{love,\ hate,\ both\}$
- $C(love)=\{I,\ you,\ both,\ and\}$
- $C(hate)=\{I,\ you,\ and\}$
- $C(you)=\{love,\ hate\}$
- $C(both)=\{I,\ love\}$
- $C(and)=\{love,\ hate\}$

### Ví dụ tính chi tiết

- $D(love,hate)$:
  - giao: $\{I,\ you,\ and\}$ có 3 phần tử
  - hợp: $\{I,\ you,\ both,\ and,\ hate,\ love\}$ có 4 phần tử thực tế theo context là $\{I, you, both, and\}$ union $\{I,you,and\}$ = 4
  - $J=3/4=0.75 \Rightarrow D=0.25$

- $D(I,you)$:
  - giao: $\{love,hate\}$ có 2
  - hợp: $\{love,hate,both\}$ có 3
  - $J=2/3\Rightarrow D=1/3\approx 0.3333$

Bạn có thể dựng full ma trận từ bảng distance đã tính:

- love-hate: 0.25 (gần nhau nhất trong nhóm nội dung tích cực/tiêu cực)
- I-you: 0.3333

---

## Đáp án nhanh

- Context sets đã liệt kê đầy đủ theo window=1
- Jaccard distance nổi bật: **D(love,hate)=0.25**, **D(I,you)=0.3333**

---

## Exam Checklist

- Xác nhận đúng **đề và block ma trận** trước khi tính.
- Kiểm tra **shape** từng phép nhân ma trận (tránh lệch chiều).
- Ghi rõ công thức dùng trước khi thay số (`tanh`, `softmax`, `cross-entropy`).
- Khi tính `softmax`, nên trừ `max(logits)` để ổn định số.
- Loss luôn lấy theo **nhãn thật**: `-ln(p_y)`.
- Làm tròn kết quả cuối cùng 4-6 chữ số thập phân và ghi đơn vị/ý nghĩa.
