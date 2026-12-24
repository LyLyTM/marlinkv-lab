# marlinkv-lab

Mô hình đồ chơi **chính xác tuyệt đối** (`fractions.Fraction`, thư viện
chuẩn thuần) của **bộ nhớ KV hồi quy cho mô hình ngôn ngữ looped**: *vì sao
chiếu hidden state lên manifold embedding và ghi vào slot KV tách khỏi
prompt lại phải đi cùng nhau, và mỗi cơ chế sụp đổ ở đâu?* Lấy cảm hứng từ
abstract của arXiv:2612.39723 — *Marlin: Recurrent KV Memory for Looped
Language Models* (Konstantinos Sarantinos, Gregory Sarantinos, nộp
23/12/2026).

> Chỉ đọc abstract. Repo này **không** tái lập hệ thống hay bất kỳ số liệu
> nào của tác giả. Nó tự định nghĩa một mô hình rời rạc nhỏ mà mọi đại
> lượng đều liệt kê/kiểm chứng exact, để soi cơ chế hai bottleneck.

## Mô hình

- Thực thể `0..n-1` có embedding hữu tỉ trên một manifold: đường thẳng
  `(i,0)`, parabol `(i,i²)`, cặp cụm cách nhau `eps`, hoặc simplex one-hot.
- Quan hệ là hàm `R` (mỗi thực thể đúng một successor). Truy vấn hai hop
  hỏi `R2[R1[a]]`, bridge là `b = R1[a]`; truy vấn cặp hỏi
  `(R2[a], R2[b])` — cần cả prompt lẫn bridge.
- Sau một vòng loop, hidden state nằm ngoài manifold: `h = e_b + shift`
  hoặc hỗn hợp `alpha·e_b + (1-alpha)·e_x`.
- Slot KV chỉ đọc được khi nội dung nằm đúng trên manifold (khớp key);
  slot thô ngoài manifold thì readout rơi về thực thể prompt.
- Chiếu = embedding gần nhất (hard) hoặc soft decoding trọng số hữu tỉ
  `1/(1+dist²)^p` rồi lấy gần nhất. Slot ghi đè một register hoặc nối
  thêm FIFO; prompt bị ghi đè tại chỗ (mất `a`) hoặc giữ tách riêng.
- Census liệt kê **toàn bộ** cặp quan hệ `n=4` (262.144 truy vấn), chuỗi
  Markov `n=5`, cây biểu thức tới 8 lá, mẫu dấu nhiễu one-hot tới `d=8`.

## Phát hiện chính (benchmark 10 bảng, ~68 giây)

- **Hai thành phần riêng lẻ đều vô dụng trên truy vấn cặp, hợp lại mới
  đủ**: census `n=4`, truy vấn cặp `(R2[a], R2[b])` đạt đúng **7/16 =
  43,75%** ở cả ba chiến lược không bộ nhớ, slot thô (không chiếu), và
  chiếu-ghi-đè-tại-chỗ (mất prompt); chỉ chiếu + slot tách riêng đạt
  100%. Mỗi thành phần riêng lẻ đóng góp đúng 0, tương tác đóng góp
  9/16. Trên truy vấn hai hop thuần, chiếu tại chỗ đã đủ 100% còn slot
  thô bằng không bộ nhớ (7/16) — bottleneck nào cắn tùy truy vấn có cần
  giữ prompt hay không. Hằng số 7/16 là đồng nhất thức
  `1/n + (1-1/n)/n` ở `n=4`.
- **Causal swap phân rã sạch**: đổi nội dung slot `b -> b'` lật đáp án
  đúng **3/4 = 1 - 1/n** số ca; đổi prompt `a -> a'` khi giữ slot lật
  **0%**, khi không slot lật 75%. Slot mang toàn bộ nhân quả của đáp án
  hai hop trong mô hình này.
- **Hình học manifold quyết định ngưỡng chiếu**: embedding đường thẳng
  chiếu đúng 6/6 tới shift `s=1/2` rồi sụp còn 1/6 ở `s=3/4` (accuracy
  hai hop 30,56%, dưới cả không bộ nhớ 43,75% ở `n=4`); parabol spacing
  giãn dần chịu tới `s=1` vẫn 5/6, `s=3` còn 3/6 (58,33%). Cùng một phép
  chiếu, manifold cong/thưa cứu được nơi manifold đều sụp.
- **Cụm embedding tạo sàn accuracy**: cặp cụm cách `eps`, shift vượt
  `eps/2` là chiếu gộp nửa trái của mỗi cặp sang nửa phải (3/6), accuracy
  hai hop kẹt ở sàn **58,33%** và không tệ thêm khi shift lớn hơn (tới
  khi chạm cụm kề) — lỗi chiếu có cấu trúc, không ngẫu nhiên.
- **Soft decoding đánh đổi, không thắng hard**: hỗn hợp
  `alpha·e_b + (1-alpha)·e_x` trên đường thẳng, hard chiếu đúng 0/20 khi
  `alpha <= 2/5`, 11/20 ở `alpha=3/4` (thực thể trung gian chen vào),
  20/20 ở `alpha=9/10`. Soft `p=1` cứu được vài ca `alpha` thấp (4/20 ở
  `alpha=2/5`) nhưng phá ca `alpha` cao (10/20 ở `alpha=9/10` so hard
  20/20); `p=4` tiệm cận hard. Trên parabol, `alpha=9/10` hard vẫn chỉ
  18/20 — độ cong làm hỗn hợp gần thực thể khác hơn chính bridge.
- **Simplex one-hot: độ lớn nhiễu không quan trọng, chỉ dấu**: với
  embedding one-hot, `dist²_i - dist²_b = 2(noise_b - noise_i)` nên chiếu
  đúng khi và chỉ khi `noise_b` là cực đại duy nhất theo dấu — census mẫu
  dấu `{-s,0,s}^d` cho 77,78% (`d=2`) tụt còn **45,83% (`d=8`)** ở mọi
  `s>0` nhỏ tùy ý. Manifold đẳng cự không có ngưỡng an toàn theo độ lớn.
- **Drift tích lũy có vách đá sắc, chiếu reset drift**: chuỗi Markov
  `n=5`, register chiếu mỗi bước đúng 100% mọi độ dài; bản thô tích lũy
  drift `t·s` đúng 100% chính xác tới `L <= 1/(2s)` (`s=1/16`: `L=8`;
  `s=1/8`: `L=4`; `s=1/4`: `L=2`) rồi sụp xuống quanh 20–30%, hồi một
  phần ở `L` rất dài khi drift đẩy decode kẹt ở thực thể biên. Một
  register ghi đè là đủ cho chuỗi Markov — với điều kiện mỗi lần ghi đều
  được chiếu.
- **Nhớ lại trung gian cũ: plateau do tái thăm**: FIFO `k` slot, chuỗi
  `L=8`, hỏi trung gian đầu tiên: `k=1` 43,75%, `k=2` và `k=3` cùng
  83,59%, `k=4` 85,94% — tăng slot có đoạn phẳng vì giá trị bị đuổi vẫn
  có thể xuất hiện lại trong slot còn giữ. Hỏi trung gian mới nhất luôn
  100% với 1 slot; độ khó nằm hoàn toàn ở live-range, không ở độ dài
  chuỗi.
- **Số slot tối thiểu là register need của cây truy vấn**: hai bridge
  cùng lúc với 1 slot ghi đè đạt 5/9 = 55,56% (`n=3`), 2 slot 100%.
  Census cây biểu thức: 1 slot không bao giờ đủ cho phép gộp nhị phân;
  tỉ lệ cây cần `<=2` slot tụt 80,00% (4 lá) xuống **14,92%** (8 lá),
  nhu cầu tối đa tăng theo log số lá (Sethi–Ullman). Bốn slot là thừa
  cho hai hop nhưng thiếu cho cây sâu cân bằng.
- **Slot thừa chỉ tốn chi phí**: mô hình chi phí exact, CoT 24 token so
  slot loop chi phí `f=3/4` token: 1 slot nhanh 15,48×, 4 slot 6,08×,
  8 slot 3,36×. Accuracy bão hòa ở live-range của truy vấn, chi phí thì
  không — cấp slot theo nhu cầu register, không cấp cố định.

## Chạy

```bash
python3 -m unittest discover -s tests   # 24 test, ~20 giây
python3 -m benchmarks.bench             # 10 bảng census, ~68 giây
```

## Giới hạn

- Slot thô "không đọc được" là giả định mô hình hóa của lab (khớp key
  exact), không phải cơ chế attention thật; attention mềm trên slot thô
  nằm ngoài phạm vi. Tương tự soft decoding ở đây là trọng số
  `1/(1+dist²)^p` tự định nghĩa, không phải differentiable soft decoding
  của tác giả.
- Quan hệ là hàm xác định một successor; quan hệ một-nhiều, bridge mơ hồ
  và nhiễu học được chưa khảo sát. Census toàn bộ chỉ tới `n=5` cho chuỗi
  và `n=4` cho cặp quan hệ.
- Mô hình chi phí là tỉ lệ exact theo tham số tự chọn, không đo phần cứng.

## English summary

An exact, standard-library-only toy model of recurrent KV memory for
looped language models (inspired by the Marlin abstract, arXiv:2612.39723;
no author system or numbers reproduced). Exhaustive census over all
relation pairs at `n=4` shows the two components are individually useless
on pair queries that need both prompt and bridge (7/16 each: no memory,
raw off-manifold slot, and projected in-place overwrite) and jointly exact
(100%), with causal-swap flips decomposing as 1-1/n for the slot and 0 for
the prompt. Projection robustness is decided by manifold geometry (line
embeddings collapse past shift 1/2, parabola spacing survives to shift 3;
clustered pairs create a 58.33% accuracy floor; one-hot simplex projection
depends only on noise sign patterns, 45.83% at d=8 for arbitrarily small
noise), soft decoding trades low-alpha rescue against high-alpha damage
rather than beating hard projection, unprojected drift on Markov chains is
exact up to a sharp length cliff `L <= 1/(2s)` then collapses, FIFO recall
of early intermediates plateaus because evicted values recur, and the
minimum slot count is the Sethi-Ullman register need of the query tree
(<=2 slots cover only 14.92% of 8-leaf trees), so fixed slot budgets are
simultaneously wasteful for two-hop queries and insufficient for balanced
deep ones.
