# Bước 3 - Làm sạch dữ liệu

> Trạng thái kỹ thuật: chương trình, báo cáo, kiểm thử và notebook đã chạy.  
> Trạng thái học thuật: chờ nhóm viết nhận xét bằng lời của mình và nghiệm thu.

## 1. Mục tiêu và dữ liệu đầu vào

Đầu vào là `data/raw/hour.csv` với 17.379 dòng, 17 cột. Quy trình tạo bản processed tái lập được mà không sửa raw, đồng thời ghi rõ mọi quyết định giữ/sửa dữ liệu.

## 2. Phương pháp và quyết định

| Vấn đề | Kết quả tính lại | Hành động |
|---|---:|---|
| Null trong bản ghi | 0 | Không `fillna`, `dropna` hoặc nội suy |
| Giờ vắng trên lưới naive | 165/17.544 (0,940492%) | Không thêm dòng, không đặt `cnt=0`, không nội suy |
| Duplicate hoàn toàn / `instant` / timestamp | 0 / 0 / 0 | Không xóa dòng |
| Timestamp không hợp lệ | 0 | Chuyển `dteday` trong bộ nhớ và thêm `timestamp` |
| Giá trị ngoài miền | 0 | Giữ nguyên mã và giá trị |
| Sai `cnt = casual + registered` | 0 | Giữ nguyên `cnt` |
| Ứng viên ngoại lai IQR | Có ở `cnt`, `hum`, `windspeed` | Giữ lại; không có bằng chứng là lỗi dữ liệu |

Sau xử lý, dữ liệu được sắp xếp tăng dần theo `timestamp`. CSV không lưu metadata datetime, vì vậy các bước sau phải đọc bằng:

```python
pd.read_csv(
    "data/processed/hour_cleaned.csv",
    parse_dates=["dteday", "timestamp"],
)
```

Các mã `season`, `yr`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`, `weathersit` được giữ nguyên; chưa one-hot encoding. Các biến thời tiết không được làm tròn, scale hoặc chuyển về Celsius.

## 3. Giờ bị khuyết

Lưới kiểm tra là giờ lịch naive từ `2011-01-01 00:00:00` đến `2012-12-31 23:00:00`, chưa gắn múi giờ hoặc điều chỉnh daylight saving time.

- Giờ kỳ vọng: 17.544.
- Timestamp quan sát phân biệt: 17.379.
- Giờ vắng: 165.
- Tỷ lệ: 0,940492%.
- Khoảng thiếu liên tiếp dài nhất: 36 giờ.

Danh sách và các phân bố theo năm, tháng, giờ nằm trong `missing_timestamps.csv` và `cleaning_report.json`. Nguyên nhân các khoảng thiếu chưa được xác minh, nên không tự bịa hoặc tự điền. Mô hình hồi quy trên các bản ghi quan sát không bắt buộc chuỗi phải đủ từng giờ; tuy nhiên, khi tạo lag/rolling ở Bước 5 phải dựa trên khoảng cách timestamp thực, không dựa đơn thuần vào vị trí dòng.

## 4. Ngoại lai IQR

Outlier là quan sát khác biệt đáng kể theo một quy tắc thống kê. Nó không đồng nghĩa lỗi dữ liệu: nhu cầu cao vào giờ cao điểm có thể hoàn toàn hợp lệ.

\[
IQR=Q_3-Q_1
\]

\[
Lower=Q_1-1.5IQR,\qquad Upper=Q_3+1.5IQR
\]

| Biến | Q1 | Q3 | IQR | Lower | Upper | Dưới | Trên | Tổng | Tỷ lệ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cnt` | 40 | 281 | 241 | -321,5 | 642,5 | 0 | 505 | 505 | 2,905806% |
| `temp` | 0,34 | 0,66 | 0,32 | -0,14 | 1,14 | 0 | 0 | 0 | 0% |
| `atemp` | 0,3333 | 0,6212 | 0,2879 | -0,09855 | 1,05305 | 0 | 0 | 0 | 0% |
| `hum` | 0,48 | 0,78 | 0,30 | 0,03 | 1,23 | 22 | 0 | 22 | 0,126590% |
| `windspeed` | 0,1045 | 0,2537 | 0,1492 | -0,1193 | 0,4775 | 0 | 342 | 342 | 1,967892% |

Các ứng viên được giữ nguyên. Không xóa, winsorize, log-transform hoặc tạo cờ từ `cnt`. Thống kê toàn bộ dữ liệu chỉ phục vụ mô tả chất lượng; nếu sau này có biến đổi học ngưỡng, phải fit trên train tương ứng.

## 5. So sánh trước và sau

| Chỉ số | Trước | Sau | Chênh lệch |
|---|---:|---:|---:|
| Dòng | 17.379 | 17.379 | 0 |
| Cột | 17 | 18 | +1 (`timestamp`) |
| Null | 0 | 0 | 0 |
| Duplicate hoàn toàn | 0 | 0 | 0 |
| Timestamp lỗi | 0 | 0 | 0 |
| Giờ vắng | 165 | 165 | 0 |
| Sai quan hệ mục tiêu | 0 | 0 | 0 |

Số dòng bị xóa: 0; thêm: 0; giá trị gốc bị sửa: 0. Mỗi giá trị `cnt` được đối chiếu trước/sau theo `instant`, không chỉ so tổng.

## 6. Data leakage

Processed data vẫn giữ `casual` và `registered` cho đối chiếu/EDA, nhưng các cột sau không được đưa vào `X`: `instant`, `casual`, `registered`, `cnt`. `yr` cần xem xét khi thiết kế dự báo dài hạn. Bước 3 chưa tạo `X`, `y`, pipeline hoặc đặc trưng từ mục tiêu.

## 7. Metadata chưa giải quyết

- Tệp/README có 17.379 bản ghi; một metadata UCI hiện tại nêu 17.389.
- README cục bộ và metadata UCI hiện tại khác ánh xạ tên `season`; giữ mã trung tính.
- Công thức chuyển `temp`/`atemp` về Celsius chưa thống nhất; không chuyển đổi.
- `weekday` 0=Chủ nhật đến 6=Thứ bảy là kết quả đối chiếu thực nghiệm; README không ghi chi tiết.
- Chưa đủ dữ liệu theo giờ tại TP.HCM; UCI 2011-2012 không tự bảo đảm dự báo 2026-2028.

## 8. Kiểm chứng kỹ thuật

- `python -m src.data_cleaning`: thành công.
- Pytest: 26/26 passed bằng Python 3.13.7 trong `.venv`.
- Raw SHA-256 trước/sau lần chạy: khớp ở cả ba tệp.
- Processed đọc lại được với 17.379×18, đúng schema, có thứ tự thời gian và không phát sinh null.
- Notebook đã chạy bằng `.venv` và lưu kết quả thực tế.

## 9. Điều kiện nghiệm thu trước Bước 4

- [x] Có dữ liệu processed và đủ sáu báo cáo Bước 3.
- [x] Kiểm thử kỹ thuật thành công.
- [x] Không làm thay đổi raw hoặc tự động xóa/điền dữ liệu.
- [ ] Nhóm viết nhận xét trong notebook bằng lời của mình.
- [ ] Nhóm giải thích được quyết định về giờ thiếu và ngoại lai.
- [ ] Nhóm xác nhận nhật ký AI và nghiệm thu Bước 3.

