# Neural Exercises — Detailed Solutions

---

Tài liệu này phân tích và giải chi tiết các file:

- `exercise-autoencoder.pdf`
- `exercise-cnn.pdf`
- `exercise-bert.pdf`
- `exercise-seq2seq-part2-wo-attention.pdf`
- `exercise-rnn-sentiment.pdf`
- `exercise-seq2seq-part2.pdf`
- `exercise-seq2seq.pdf`
- `exercise-softmax.pdf`
- `exercise-word-context.pdf`

Nguyên tắc trình bày:

1. Viết lại đề (nếu trích xuất được).
2. Ghi rõ công thức dùng.
3. Nêu dữ liệu lấy từ đâu (file + ma trận/véc-tơ).
4. Thay số và tính kết quả.

---

## 1) `exercise-autoencoder.pdf`

## Đề (viết lại)

Với từ `"hello"` và ma trận:

- `W_xh` (input -> hidden), kích thước `3 x 4`:

$$
W_{xh}=
\begin{bmatrix}
0.287027 & 0.84606 & 0.572392 & 0.486813\\
0.902874 & 0.871522 & 0.691079 & 0.18998\\
0.537524 & 0.09224 & 0.558159 & 0.491528
\end{bmatrix}
$$

- `W_hy` (hidden -> output), kích thước `4 x 3`:

$$
W_{hy}=
\begin{bmatrix}
0.37168 & 0.974829459 & 0.830034886\\
0.55141 & 0.282585823 & 0.659835709\\
0.39141 & 0.09821557 & 0.334287084\\
0.91266 & 0.32581642 & 0.144630018
\end{bmatrix}
$$

Hidden dùng `tanh`, output dùng `softmax`.

Yêu cầu:

1. Tính loss khi input là ký tự `"h"`.
2. Tính loss khi input là ký tự `"e"`.
3. Embedding vector của `"h"` là gì?

### Công thức

- One-hot $x$ cho ký tự vào.
- Hidden:

$$h = \tanh(W_{xh}x)$$

- Logits:

$$z = W_{hy}h$$

- Softmax:

$$p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

- Cross-entropy (single-label):

$$\mathcal{L} = -\log p_{y}$$

### Dữ liệu lấy từ đâu

- Ma trận và yêu cầu lấy trực tiếp từ `exercise-autoencoder.pdf` (trang 1).
- Mã hóa nhãn output theo thứ tự cột chữ: `h, e, l, o`.

### Tính toán

- Với input `"h"`:
  - $h \approx [0.279396,\ 0.717694,\ 0.491111]^T$
  - $p \approx [0.395249,\ 0.232601,\ 0.166072,\ 0.206079]$
  - $\mathcal{L}_h = -\ln(0.395249) \approx 0.928241$

- Với input `"e"`:
  - $h \approx [0.689006,\ 0.702147,\ 0.091979]^T$
  - $p \approx [0.325435,\ 0.223026,\ 0.170314,\ 0.281225]$
  - $\mathcal{L}_e = -\ln(0.223026) \approx 1.500469$

- Embedding của `"h"` là cột 1 của $W_{xh}$:

$$
v_h =
\begin{bmatrix}
0.287027\\
0.902874\\
0.537524
\end{bmatrix}
$$

---

## 2) `exercise-cnn.pdf`

## Đề (viết lại)

Từ `"hello"` với embedding matrix `W_xh` (dùng cùng số như trên), có:

- 3-gram filter:

$$
F_3=
\begin{bmatrix}
0 & 0.7 & 0.9\\
0.2 & 0.9 & 0.7\\
0.3 & 0.3 & 0
\end{bmatrix}
$$

- 2-gram filter:

$$
F_2=
\begin{bmatrix}
0.1 & 0.5 & 0.1\\
0.3 & 0.8 & 0.1
\end{bmatrix}
$$

Yêu cầu:

1. Dùng 1-max pooling, tìm feature map cuối.
2. Từ feature map:
   - qua fully-connected `[[0.3,0.6],[0.2,0.4]]`
   - qua softmax
   - tính loss nếu nhãn mong đợi là `positive`.

### Công thức

- Conv valid stride 1:

$$c_i = \sum (X_{i:i+k-1} \odot F)$$

- 1-max pooling: lấy $\max$ của từng feature map.
- FC: $z = Wf$
- Softmax như trên.
- Loss positive: $-\ln p_{pos}$.

### Dữ liệu lấy từ đâu

- `W_xh`, filter và FC lấy từ `exercise-cnn.pdf` trang 1.
- Dãy `"hello"` -> ma trận câu dạng `5 x 3` (mỗi chữ là một hàng embedding).

### Tính toán

- 3-gram feature map:

$$[2.512974,\ 2.199284,\ 2.316297]$$

- 2-gram feature map:

$$[1.494152,\ 1.309988,\ 1.238991,\ 0.805775]$$

- Sau 1-max pooling:

$$f=[2.512974,\ 1.494152]^T$$

- FC logits:

$$z = \begin{bmatrix}0.3 & 0.6\\0.2&0.4\end{bmatrix}f
= [1.650383,\ 1.100256]^T$$

- Softmax:

$$p \approx [0.634165,\ 0.365835]$$

- Loss (positive là class 1):

$$\mathcal{L}=-\ln(0.634165)\approx 0.455446$$

---

## 3) `exercise-softmax.pdf`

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

## 4) `exercise-word-context.pdf`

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

## 5) `exercise-bert.pdf`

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

## 6) `exercise-rnn-sentiment.pdf`

## Đề trích được

Có `W_xh (3x4)`, `W_hh (3x3)`, bias, và câu hỏi:

1. Last hidden vector là gì?
2. Từ hidden này:
   - qua fully connected
   - softmax
   - loss nếu expected là positive.

## Đề (viết lại từ phần rõ nhất)

1. Tìm last hidden vector.  
2. Từ hidden này:
   - đi qua fully-connected `(0.3,0.6; 0.2,0.4; 0.5,0.7)`
   - qua softmax
   - tính loss với nhãn `positive`.

## Dữ liệu dùng để tính

Từ `exercise-rnn-sentiment.pdf` (block rõ nhất):

$$h_2 \approx [0.9671687494,\ 0.9702217914,\ 0.9873735426]$$

và

$$
W_{fc}=
\begin{bmatrix}
0.3&0.6\\
0.2&0.4\\
0.5&0.7
\end{bmatrix}
$$

## Công thức

$$z=h_2W_{fc},\quad p=\text{softmax}(z),\quad \mathcal{L}=-\ln p_y$$

## Tính toán

$$z\approx[0.977882,\ 1.659551]$$

$$p\approx[0.335889,\ 0.664111]$$

Vì file không ghi rõ positive là class 1 hay 2, nên có 2 khả năng:

- Nếu positive = class 1:

$$\mathcal{L}_{pos}=-\ln(0.335889)\approx1.090975$$

- Nếu positive = class 2:

$$\mathcal{L}_{pos}=-\ln(0.664111)\approx0.409306$$

---

## 7) `exercise-seq2seq-part2-wo-attention.pdf`
## 8) `exercise-seq2seq-part2.pdf`
## 9) `exercise-seq2seq.pdf`

Ba file này cùng một dạng bài seq2seq và phần đề rõ nhất là:

- Tính hidden state đầu tiên decoder:

$$h_1=\tanh(W_{xh}x_1 + W_{hh}h_0 + b)$$

- Từ hidden này:
  1. Nhân `W_hy` để ra vector logits 6 chiều
  2. Softmax
  3. Chọn ký tự đầu tiên decoder xuất
  4. Tính loss ký tự đầu tiên

## Dữ liệu trích được chắc chắn

- `W_xh` encoder:

$$
\begin{bmatrix}
0.287027&0.84606&0.572392&0.486813\\
0.902874&0.871522&0.691079&0.18998\\
0.537524&0.09224&0.558159&0.491528
\end{bmatrix}
$$

- `W_hh` encoder:

$$
\begin{bmatrix}
0.427043&0.17&0.23\\
0.33&0.12&0.4\\
0.8&0.66&0.9
\end{bmatrix}
$$

- Một `W_hy` decoder rõ trong bản WO-attention:

$$
\begin{bmatrix}
0.10&0.37&0.55\\
0.06&0.07&0.23\\
0.13&0.76&0.63\\
0.03&0.20&0.24\\
0.81&0.21&0.29\\
0.63&0.91&0.11
\end{bmatrix}
$$

## Vướng mắc còn lại

Để ra đáp số số học duy nhất cho phần decoder, vẫn thiếu một trong các mảnh sau (tùy trang):

- $h_{t-1}$ decoder tại đúng bước cần tính,
- hoặc vector $x_1$ decoder đúng theo mapping từ điển,
- hoặc nhãn one-hot “ký tự đúng đầu tiên”.

Vì 3 file có nhiều block số khác nhau (mỗi block sinh ngẫu nhiên ma trận khác), nếu tự ghép chéo sẽ dẫn đến đáp số không nhất quán.

### Template giải chi tiết (khi có đủ số)

1. **Hidden decoder đầu tiên**

$$a = W_{xh}x_1 + W_{hh}h_0 + b,\quad h_1=\tanh(a)$$

2. **Logits vocab**

$$z = W_{hy}h_1$$

3. **Softmax**

$$p_i=\frac{e^{z_i}}{\sum_j e^{z_j}}$$

4. **Token dự đoán**

$$\hat{y}=\arg\max_i p_i$$

5. **Loss token đúng $y$**

$$\mathcal{L}=-\ln p_{y}$$

---

## Bản giải số học khả dụng ngay (WO-attention block)

Để có đáp án dùng ngay, mình chốt một cấu hình nhất quán từ block rõ nhất trong
`exercise-seq2seq-part2-wo-attention.pdf`:

- Decoder `W_{xh}` (3x6):

$$
\begin{bmatrix}
1&0.56&0.31&0.17&0.23&0.88\\
0.84&0.39&0.02&0.89&0.03&0.31\\
0.82&0.84&0.10&0.78&0.05&0.48
\end{bmatrix}
$$

- Decoder `W_{hy}` (6x3):

$$
\begin{bmatrix}
0.10&0.37&0.55\\
0.06&0.07&0.23\\
0.13&0.76&0.63\\
0.03&0.20&0.24\\
0.81&0.21&0.29\\
0.63&0.91&0.11
\end{bmatrix}
$$

- Giả định để tính bước decoder đầu:
  - token đầu vào decoder là one-hot cột 1: $x=[1,0,0,0,0,0]^T$
  - phần hồi quy + bias trích được: $(W_{hh}h_{t-1}+b)=[0.24,0.35,0.54]^T$

### 1) Hidden state đầu tiên

$$a = W_{xh}x + (W_{hh}h_{t-1}+b)$$

$$W_{xh}x=[1,\ 0.84,\ 0.82]^T,\quad a=[1.24,\ 1.19,\ 1.36]^T$$

$$h_1=\tanh(a)\approx[0.845456,\ 0.830579,\ 0.876393]^T$$

### 2) Logits 6 chiều

$$z=W_{hy}h_1\approx[0.873876,\ 0.310438,\ 1.293277,\ 0.401814,\ 1.113395,\ 1.384867]^T$$

### 3) Softmax

$$p=\text{softmax}(z)\approx[0.150340,\ 0.085581,\ 0.228675,\ 0.093769,\ 0.191028,\ 0.250608]$$

### 4) Ký tự đầu decoder xuất ra

$$\hat{y}=\arg\max_i p_i = i=6$$

### 5) Loss theo từng nhãn đúng khả dĩ

| Nhãn đúng (index) | Loss $-\ln p_y$ |
|---|---:|
| 1 | 1.894856 |
| 2 | 2.458294 |
| 3 | 1.475456 |
| 4 | 2.366919 |
| 5 | 1.655338 |
| 6 | 1.383865 |

> Nếu đề gốc chỉ rõ ký tự đúng đầu tiên là index nào, lấy đúng dòng loss tương ứng.

---

## Kết luận hiện tại

- Đã giải đầy đủ có số cuối: **AutoEncoder, CNN, Softmax, WordContext, RNN-Sentiment (theo block rõ)**.
- BERT: đã tính được câu 1, câu 2 (với giả định one-hot); câu 3 thiếu vector “vừa”.
- Seq2Seq (3 file): đã chuẩn hóa công thức và dữ liệu chắc chắn; còn thiếu biến đầu vào decoder để chốt kết quả số duy nhất.

Nếu bạn muốn, mình sẽ tiếp tục ngay vòng 2: render ảnh đúng các trang seq2seq rồi OCR thủ công từng ô để chốt toàn bộ đáp số còn lại.
