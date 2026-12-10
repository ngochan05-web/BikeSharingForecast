# Bước 1 — Xác định bài toán

> Trạng thái: **Đã được nhóm xác nhận ngày 2026-11-27**  
> Phạm vi: chỉ thiết kế bài toán; chưa phân tích dữ liệu, tính baseline hay huấn luyện mô hình.

## 1. Tóm tắt quyết định bài toán

Đề tài được định hướng là **bài toán dự đoán (predictive task)**, không chỉ là mô tả. Mô tả và EDA sẽ hỗ trợ hiểu dữ liệu, nhưng đầu ra chính của nghiên cứu là ước lượng nhu cầu thuê xe chưa biết.

- Kiểu học: **học có giám sát (supervised learning)** vì dữ liệu lịch sử có nhãn `cnt`.
- Dạng bài toán: **hồi quy (regression)** vì `cnt` là đại lượng số. Đây không phải phân lớp (classification) hay phân cụm (clustering).
- Đối tượng nghiên cứu: nhu cầu sử dụng hệ thống xe đạp công cộng theo thời gian trong bối cảnh Washington D.C.
- Đơn vị quan sát/dự đoán: **một giờ của toàn hệ thống**.
- Độ phân giải: dự đoán **theo giờ**, phù hợp với `hour.csv` và hữu ích hơn dữ liệu ngày cho vận hành trong ngày.
- Đầu ra dự kiến: số lượt thuê xe trong một giờ. Khi trình bày có thể làm tròn/giới hạn dự đoán không âm theo quy tắc được xác nhận ở bước mô hình hóa.

Ý nghĩa thực tiễn gồm hỗ trợ lập kế hoạch năng lực, bố trí nhân sự, bảo trì và cảnh báo các khung giờ có nhu cầu cao/thấp. Dự đoán tổng nhu cầu toàn hệ thống chỉ là tín hiệu hỗ trợ; nó **không trực tiếp cho biết cần chuyển bao nhiêu xe giữa các trạm**.

### Quyết định đã xác nhận

- [x] Độ phân giải theo giờ và phạm vi toàn hệ thống.
- [x] Chân trời vận hành 24 giờ tiếp theo, xuất một dự đoán riêng cho từng giờ.
- [x] Bài toán chính tại Washington D.C.; TP. Hồ Chí Minh là hướng mở rộng có điều kiện.

## 2. Biến mục tiêu và đặc trưng đầu vào dự kiến

### 2.1. Biến mục tiêu

Chọn `cnt`: tổng số lượt thuê xe được ghi nhận trong một giờ. Theo mô tả bộ dữ liệu, quan hệ cấu thành là:

\[
cnt = casual + registered
\]

`cnt` đo **số lượt thuê/giao dịch**, không phải số xe vật lý duy nhất. Một xe có thể phát sinh nhiều lượt trong các giờ khác nhau; vì vậy không thể suy ra trực tiếp số xe cần điều phối chỉ từ `cnt`.

### 2.2. Nhóm đặc trưng dự kiến

Chỉ lựa chọn chính thức sau khi đối chiếu data dictionary và bối cảnh dự báo:

- Thời gian: giờ (`hr`), tháng (`mnth`), năm, thứ/ngày trong tuần; có thể biểu diễn chu kỳ giờ/tháng ở Bước 5.
- Lịch: `weekday`, `workingday`; cần kiểm tra định nghĩa ngày làm việc.
- Mùa: `season`.
- Ngày lễ: `holiday`.
- Thời tiết: `weathersit`, nhiệt độ `temp`, nhiệt độ cảm nhận `atemp`, độ ẩm `hum`, tốc độ gió `windspeed`.

Điều kiện sử dụng quan trọng: tại thời điểm dự báo tương lai, thời tiết thực tế chưa biết. Nghiên cứu phải nói rõ đang dùng thời tiết quan sát (đánh giá quan hệ/hồi cứu), dự báo thời tiết, hay giả định kịch bản.

### 2.3. Rò rỉ dữ liệu (data leakage)

Không dùng `casual` và `registered` làm đầu vào để dự đoán `cnt`, bởi tổng của hai biến này chính là nhãn. Mô hình khi đó được cung cấp đáp án hoặc thành phần tạo ra đáp án, làm chỉ số đánh giá tốt giả tạo và không dùng được trước thời điểm quan sát lượt thuê.

Các nguy cơ khác cần kiểm tra ở bước sau:

- Tiền xử lý, điền thiếu, chuẩn hóa hoặc tính trung bình trên toàn bộ dữ liệu trước khi chia.
- Đặc trưng rolling/lag vô tình chứa hiện tại hoặc tương lai.
- Baseline được tính từ validation/test.
- Dùng thời tiết quan sát sau thời điểm dự báo thay cho thông tin thực sự có sẵn.
- Chia ngẫu nhiên khiến các thời điểm tương lai lọt vào tập huấn luyện.

### Quyết định và công việc đã/chưa xác nhận

- [ ] Đối chiếu từng biến với mô tả chính thức của UCI ở Bước 2.
- [ ] Lập bảng “đặc trưng có sẵn tại thời điểm dự báo” cho từng kịch bản.
- [x] Chân trời dự báo là 24 giờ tiếp theo; phải phân biệt đánh giá hồi cứu bằng thời tiết quan sát với vận hành bằng dự báo thời tiết.

## 3. Mục tiêu nghiên cứu

Các mục tiêu dưới đây có thể đánh giá được nhưng cần nhóm hiệu chỉnh cách diễn đạt:

1. Mô tả phân bố và quy luật biến động của `cnt` theo giờ, ngày, mùa và loại ngày trên dữ liệu nghiên cứu.
2. Định lượng và trực quan hóa mối liên hệ giữa nhu cầu với thời gian, nhiệt độ và điều kiện mưa/thời tiết, đồng thời không diễn giải tương quan thành quan hệ nhân quả.
3. Xây dựng quy trình hồi quy có khả năng tái lập với ba mô hình dự kiến: Linear Regression, Random Forest Regressor và Gradient Boosting Regressor.
4. Đánh giá các mô hình trên phần dữ liệu tương lai giữ lại và so sánh với Hourly Mean Baseline bằng MAE chính, cùng RMSE và \(R^2\).
5. Phấn đấu giảm MAE ít nhất 20% so với baseline chính; đây là mục tiêu nghiên cứu, không phải kết quả cam kết.
6. Diễn giải cách dự đoán tổng nhu cầu có thể hỗ trợ lập kế hoạch năng lực, nhân sự và điều phối ở cấp hệ thống, đồng thời nêu rõ giới hạn khi thiếu dữ liệu cấp trạm.
7. Phân loại khả năng nghiên cứu 2026–2028 thành dự báo thực tế, kiểm thử hồi cứu hoặc dự báo theo kịch bản, và xác định dữ liệu bổ sung cần có cho mỗi loại.

## 4. Câu hỏi nghiên cứu

1. Dữ liệu hồi quy có thứ tự thời gian và yếu tố thời tiết cần được chia train/validation/test như thế nào để mô phỏng việc dự báo tương lai và đánh giá trung thực?
2. Các đặc trưng mùa, ngày lễ, ngày làm việc và giờ cao điểm nên được định nghĩa, mã hóa và sử dụng thế nào mà không gây rò rỉ dữ liệu?
3. Global Mean, Hourly Mean và Hour–Workingday Mean khác nhau ra sao; các mô hình học máy giảm MAE bao nhiêu phần trăm so với Hourly Mean Baseline?
4. Nhiệt độ và điều kiện mưa/thời tiết liên hệ thế nào với `cnt` theo từng giờ hoặc mùa? Những biểu đồ phù hợp có thể gồm đường/xu hướng theo nhiệt độ, boxplot theo điều kiện thời tiết và heatmap giờ–ngày, kèm số quan sát để tránh kết luận từ nhóm hiếm.
5. Dự đoán nhu cầu toàn hệ thống có thể hỗ trợ kế hoạch năng lực, nhân sự và điều phối thế nào, và cần thêm dữ liệu cấp trạm nào để chuyển thành quyết định tái cân bằng xe?
6. Cần đáp ứng điều kiện dữ liệu, định nghĩa biến, hạ tầng, hành vi sử dụng và đánh giá dịch chuyển miền (domain shift) nào trước khi mở rộng sang TP. Hồ Chí Minh hoặc dự báo 2026–2028?

## 5. Đường cơ sở (baseline)

Ký hiệu tập huấn luyện là \(\mathcal{D}_{train}\), có \(n\) quan sát; \(y_i\) là `cnt`, \(h_i\) là giờ và \(w_i\) là loại ngày làm việc. Mọi trung bình dưới đây **chỉ tính từ tập huấn luyện tương ứng**. Với nhóm chưa xuất hiện trong train, phải định nghĩa quy tắc fallback (dự kiến dùng trung bình toàn cục) ở bước triển khai.

### 5.1. Global Mean Baseline

\[
\hat{y}(x)=\bar{y}_{train}=\frac{1}{n}\sum_{i\in\mathcal{D}_{train}}y_i
\]

Nguyên lý: mọi quan sát nhận cùng một dự đoán bằng nhu cầu trung bình của train.

- Ưu điểm: cực kỳ đơn giản, dễ tái lập, là mốc tối thiểu để kiểm tra pipeline.
- Hạn chế: bỏ qua hoàn toàn chu kỳ theo giờ, lịch và thời tiết.

### 5.2. Hourly Mean Baseline — baseline chính

Với giờ cần dự đoán là \(h\):

\[
\hat{y}(h)=\frac{1}{|S_h|}\sum_{i\in S_h}y_i,\qquad
S_h=\{i\in\mathcal{D}_{train}:h_i=h\}
\]

Nguyên lý: dự đoán bằng trung bình train của cùng giờ trong ngày.

- Ưu điểm: nắm bắt chu kỳ ngày và giờ cao/thấp điểm; đơn giản, dễ giải thích và phù hợp bài toán theo giờ.
- Hạn chế: không phân biệt ngày làm việc, mùa, xu hướng theo năm hay thời tiết.

Đây là baseline chính vì mạnh và phù hợp hơn Global Mean nhưng vẫn đủ đơn giản để việc cải thiện của mô hình có ý nghĩa.

### 5.3. Hour and Workingday Mean Baseline

Với cặp giờ \(h\) và loại ngày \(w\):

\[
\hat{y}(h,w)=\frac{1}{|S_{h,w}|}\sum_{i\in S_{h,w}}y_i,\qquad
S_{h,w}=\{i\in\mathcal{D}_{train}:h_i=h,\ w_i=w\}
\]

Nguyên lý: dự đoán bằng trung bình của đúng nhóm giờ và loại ngày làm việc.

- Ưu điểm: phản ánh khác biệt lịch đi làm và có thể là baseline cạnh tranh hơn.
- Hạn chế: nhóm nhỏ hơn nên trung bình kém ổn định; vẫn bỏ qua mùa, xu hướng và thời tiết; cần fallback cho nhóm thiếu.

Ở Bước 1 chỉ chốt thiết kế, **chưa tính bất kỳ kết quả baseline nào**.

## 6. Mô hình học máy dự kiến

| Mô hình | Lý do chọn | Ưu điểm | Hạn chế |
|---|---|---|---|
| Linear Regression | Mốc mô hình học máy tuyến tính, dễ đối chiếu với baseline | Nhanh, dễ giải thích hệ số, giúp phát hiện pipeline bất thường | Khó biểu diễn phi tuyến/tương tác nếu không tạo đặc trưng; nhạy với đa cộng tuyến và ngoại lệ |
| Random Forest Regressor | Phù hợp quan hệ phi tuyến và tương tác giữa giờ, lịch, thời tiết | Ít giả định, khá bền, có chỉ báo độ quan trọng đặc trưng | Tốn tài nguyên hơn, khó giải thích từng dự đoán, không ngoại suy xu hướng tốt |
| Gradient Boosting Regressor | Học tuần tự để sửa sai và mô hình hóa cấu trúc phức tạp | Thường hiệu quả với dữ liệu bảng, nắm bắt phi tuyến | Nhạy với siêu tham số, có nguy cơ overfit và cần tinh chỉnh có kiểm soát |

Chưa có bằng chứng để khẳng định mô hình nào tốt nhất trước thực nghiệm.

## 7. Độ đo và tiêu chí thành công

Với \(n\) quan sát, giá trị thật \(y_i\), dự đoán \(\hat y_i\), và \(\bar y\) là trung bình giá trị thật trên tập đang đánh giá:

### MAE — độ đo chính

\[
MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|
\]

MAE là sai lệch tuyệt đối trung bình, có đơn vị **lượt thuê mỗi giờ**, dễ diễn giải. Thấp hơn là tốt hơn.

### RMSE

\[
RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2}
\]

RMSE phạt mạnh các sai số lớn, hữu ích khi bỏ lỡ giờ cao điểm gây hậu quả vận hành đáng kể. Thấp hơn là tốt hơn và vẫn có đơn vị lượt thuê mỗi giờ.

### Hệ số xác định \(R^2\)

\[
R^2=1-\frac{\sum_{i=1}^{n}(y_i-\hat y_i)^2}{\sum_{i=1}^{n}(y_i-\bar y)^2}
\]

\(R^2\) thể hiện phần biến thiên được mô hình giải thích so với dự đoán bằng trung bình trên tập đánh giá. Giá trị gần 1 tốt hơn; có thể bằng 0 hoặc âm. Đây không phải phần trăm chính xác.

### Phần trăm cải thiện MAE

\[
Improvement(\%)=\frac{MAE_{baseline}-MAE_{model}}{MAE_{baseline}}\times100\%
\]

Tiêu chí thành công dự kiến:

- MAE của mô hình thấp hơn Hourly Mean Baseline trên test giữ lại.
- Mục tiêu phấn đấu: cải thiện MAE ít nhất 20%; không bảo đảm đạt được.
- Không có rò rỉ dữ liệu và test không tham gia lựa chọn/tinh chỉnh.
- Có thể tái lập từ dữ liệu, môi trường, mã, seed và cấu hình được ghi nhận.
- Nhóm giải thích được kết quả, sai số và giới hạn; không chỉ báo cáo một con số tổng hợp.

## 8. Phương pháp thực nghiệm dự kiến

1. Tạo mốc thời gian và sắp xếp tăng dần theo thời gian.
2. Chia theo thời gian dự kiến 60% train, 20% validation, 20% test; không shuffle. Mốc ngày cụ thể chỉ chốt sau khi kiểm tra phạm vi dữ liệu ở Bước 2.
3. Dùng validation và/hoặc `TimeSeriesSplit` dạng expanding window trên phần phát triển mô hình. Bảo đảm thứ tự thời gian và cân nhắc khoảng cách (gap) nếu đặc trưng trễ yêu cầu.
4. Dùng `Pipeline` và `ColumnTransformer` để gắn tiền xử lý với mô hình.
5. Fit mọi bước học tham số (imputation, scaling, encoding theo dữ liệu, chọn đặc trưng...) chỉ trên train của từng fold/lần chia.
6. Dùng `random_state=42` khi thành phần hỗ trợ.
7. Dùng validation/cross-validation để chọn mô hình và siêu tham số; chỉ đánh giá test một lần sau khi khóa quy trình.
8. Chia theo thời gian 60/20/20, không shuffle; dùng `TimeSeriesSplit` và `random_state=42` khi phù hợp.
9. Giữ dự đoán dạng số thập phân khi đánh giá. Khi áp dụng quy tắc nghiệp vụ, chuyển dự đoán âm về 0; chỉ làm tròn ở lớp hiển thị cho người dùng.

Đây là phương án ban đầu, chưa phải mã huấn luyện.

## 9. Phạm vi và giới hạn

- **Khác biệt địa lý:** Washington D.C. và TP. Hồ Chí Minh khác về khí hậu, mùa mưa, hạ tầng xe đạp, giao thông, văn hóa, chính sách, giá và thiết kế hệ thống. Không chuyển mô hình trực tiếp mà không đánh giá domain shift và hiệu chỉnh bằng dữ liệu địa phương.
- **Tuổi dữ liệu:** dữ liệu UCI 2011–2012 phản ánh hành vi và hệ thống tại thời điểm cũ; mô hình có thể học quy luật không còn đúng cho 2026–2028.
- **Thay đổi quy mô:** số xe, số trạm, vùng phục vụ và mức độ phổ biến có thể tăng; `cnt` tuyệt đối thay đổi chỉ vì năng lực hệ thống, không chỉ vì thời tiết/thời gian.
- **Thời tiết dài hạn:** dự báo thời tiết chính xác theo giờ cho nhiều tháng/năm là không khả thi; dự báo 2026–2028 phải dùng kịch bản khí hậu/thời tiết hoặc cập nhật cuốn chiếu, và ghi rõ bất định.
- **Dữ liệu hiện đại:** có thể xem xét dữ liệu Capital Bikeshare mới hơn ở bước thu thập, nhưng phải kiểm tra giấy phép, schema, thay đổi hệ thống và khả năng ghép thời tiết; chưa khẳng định tính sẵn có/phù hợp ở Bước 1.
- **Việt Nam:** dự báo thực tế cần lịch sử thuê đủ dài và đại diện, timestamp, dữ liệu trạm/xe, trạng thái hết xe/chỗ, thời tiết địa phương, ngày lễ/sự kiện, thay đổi giá/vận hành và quy trình kiểm chứng theo thời gian.
- **Điều phối:** dữ liệu tổng theo giờ không có nguồn–đích, tồn kho hoặc sức chứa từng trạm, nên không xác định được nơi lấy/đặt xe. Muốn tối ưu tái cân bằng cần dữ liệu cấp trạm và một bài toán vận hành riêng.
- **Quan hệ không nhân quả:** kết quả mô hình dự đoán và tương quan không tự chứng minh thời tiết hay lịch là nguyên nhân.

## 10. Phân biệt dự báo 2026–2028

- **Kiểm thử hồi cứu (backtesting):** giả lập dự báo quá khứ bằng cách huấn luyện trên thời điểm trước và kiểm tra ở thời điểm sau; dùng để đánh giá phương pháp, không phải dự báo 2026–2028.
- **Dự báo theo kịch bản (scenario forecasting):** nhập các giả định về thời tiết, quy mô và lịch tương lai để trả lời “nếu... thì...”; kết quả phụ thuộc giả định.
- **Dự báo thực tế:** cần dữ liệu cập nhật gần thời điểm dự báo, biến ngoại sinh thực sự sẵn có, giám sát drift và đánh giá ngoài mẫu. UCI 2011–2012 một mình không đủ để tuyên bố độ chính xác thực tế cho 2026–2028.

## 11. Quyết định nhóm đã xác nhận

- [x] Chân trời dự báo vận hành: 24 giờ tiếp theo, kết quả riêng từng giờ.
- [x] Phạm vi dự báo toàn hệ thống.
- [x] Hourly Mean là baseline chính; Global Mean và Hour–Workingday Mean là baseline bổ sung.
- [x] MAE là độ đo chính, RMSE và \(R^2\) là bổ sung; 20% là mục tiêu phấn đấu, không phải cam kết.
- [x] Dự đoán âm chuyển về 0; giữ số thập phân khi đánh giá và chỉ làm tròn khi hiển thị.
- [x] Chia theo thời gian 60/20/20, không shuffle; `TimeSeriesSplit`; `random_state=42` khi phù hợp.
- [x] 2026–2028 ưu tiên dự báo theo kịch bản và nghiên cứu dữ liệu hiện đại.
- [x] Phân biệt backtesting dùng thời tiết quan sát với vận hành dùng dự báo thời tiết.
- [x] TP. Hồ Chí Minh là hướng phát triển cho đến khi có dữ liệu địa phương phù hợp.

## 12. Checklist đối chiếu Bước 1

- [x] Phân loại dự đoán, supervised learning và regression.
- [x] Xác định đối tượng, đơn vị và độ phân giải theo giờ.
- [x] Chọn `cnt`, nêu nhóm đầu vào và cảnh báo `casual`/`registered`.
- [x] Phân biệt lượt thuê với số xe vật lý.
- [x] Đề xuất ít nhất 5 mục tiêu đánh giá được.
- [x] Xây dựng 6 câu hỏi nghiên cứu theo yêu cầu.
- [x] Thiết kế 3 baseline, công thức, ưu/nhược điểm; chọn Hourly Mean.
- [x] Đề xuất 3 mô hình mà không khẳng định mô hình tốt nhất.
- [x] Trình bày MAE, RMSE, \(R^2\), công thức cải thiện và tiêu chí thành công.
- [x] Mô tả chia thời gian 60/20/20, TimeSeriesSplit, Pipeline và chống leakage.
- [x] Nêu phạm vi Washington D.C., điều kiện cho TP. Hồ Chí Minh và giới hạn 2026–2028.
- [x] Chưa tải dữ liệu, chưa tính baseline, chưa huấn luyện, chưa xây website.
- [ ] Nhóm rà soát, viết lại phần phân tích và xác nhận các quyết định ở trên.

