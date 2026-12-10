# Bước 4 - Phần B1: Phân bố nhu cầu `cnt`

> Đây là hướng dẫn triển khai, không phải bài làm hoàn chỉnh. Nhóm trực tiếp viết thân hai hàm, chạy test và giải thích kết quả trước khi sang B2.

## 1. Đầu vào cố định

```python
cleaned = load_cleaned_data()
boundaries = determine_temporal_boundaries(cleaned)
eda_data = select_eda_scope(cleaned, boundaries)
```

Trước khi tính, nhóm cần assert phạm vi khớp `eda_scope.json`: từ 2011-01-01 00:00 đến 2012-03-15 23:00. Không dùng validation/test và không hard-code 10.437 trong hàm.

## 2. `summarize_target()`

Thuật toán đề xuất:

1. Kiểm tra cột `cnt`; nếu thiếu, raise `KeyError` với thông báo rõ.
2. Nếu DataFrame rỗng, raise `ValueError`.
3. Lấy một Series số bằng `pd.to_numeric(dataframe["cnt"], errors="raise")`.
4. Không `dropna` âm thầm; nếu có null mới, dừng và báo chất lượng dữ liệu.
5. Tính `count`, `mean`, `median`, `std(ddof=1)`, `min`, `max`.
6. Tính Q1/Q3 bằng `quantile(0.25)` và `quantile(0.75)`; `iqr = q3 - q1`.
7. Tính `skewness = series.skew()`.
8. Trả DataFrame một dòng đúng schema trong docstring.

Ý nghĩa:

- Mean: trung bình số lượt thuê/giờ, nhạy với giá trị lớn.
- Median: trung điểm của phân bố, bền hơn với giá trị cực đoan.
- Standard deviation: mức phân tán quanh mean; dùng mẫu `ddof=1`.
- Q1/Q3: 25% và 75% quan sát không vượt quá các ngưỡng tương ứng.
- IQR: độ rộng 50% dữ liệu trung tâm.
- Skewness: dấu/hướng bất đối xứng; phải tính trước khi nhận xét.

Khung thân hàm để nhóm điền:

```python
def summarize_target(dataframe: pd.DataFrame) -> pd.DataFrame:
    # TODO 1: validate input
    # TODO 2: tạo cnt Series và xác nhận không null
    # TODO 3: tính q1, q3
    # TODO 4: tạo dict statistics từ API Pandas
    # TODO 5: trả pd.DataFrame([statistics])
    ...
```

## 3. `plot_target_distribution()`

Quy tắc bins Freedman-Diaconis:

\[
width = 2\times IQR\times n^{-1/3}
\]

Nếu `IQR > 0` và `max > min`, có thể tính `ceil((max-min)/width)`. Nếu IQR bằng 0 hoặc width không hợp lệ, dùng fallback `ceil(sqrt(n))`. Nhóm nên giới hạn hợp lý, ví dụ 10–100 bins, và ghi quy tắc trong chú thích biểu đồ.

Khung triển khai:

```python
def plot_target_distribution(dataframe: pd.DataFrame) -> plt.Figure:
    # TODO 1: configure_plot_style và gọi summarize_target
    # TODO 2: tính bins từ dữ liệu, không hard-code kết quả nghiên cứu
    # TODO 3: fig, ax = plt.subplots(figsize=(12, 6))
    # TODO 4: sns.histplot(..., ax=ax), không bỏ ngoại lai
    # TODO 5: ax.axvline(mean/median), set title/xlabel/ylabel
    # TODO 6: ghi n, phạm vi train, nguồn và quy tắc bins
    # TODO 7: return fig; không plt.show, không đóng figure tại đây
    ...
```

Sau khi kiểm tra figure:

```python
statistics = summarize_target(eda_data)
figure = plot_target_distribution(eda_data)
statistics.to_csv(EDA_TABLES_DIR / "target_statistics.csv", index=False)
save_figure(figure, EDA_FIGURES_DIR / "01_target_distribution.png")
```

## 4. Test nhóm cần thêm sau khi viết hàm

- Series `[1, 2, 3, 4]`: mean=2,5; median=2,5; Q1=1,75; Q3=3,25; IQR=1,5.
- DataFrame rỗng phải raise `ValueError`.
- Thiếu `cnt` phải raise `KeyError`.
- Một quan sát: `std` và skewness có thể là NaN; không đổi thành 0.
- So sánh deep copy trước/sau để chứng minh đầu vào không đổi.
- Figure phải có title, xlabel, ylabel; có ít nhất hai đường mean/median.
- Sau `save_figure`, PNG tồn tại và không rỗng.

Không dùng dữ liệu kiểm thử nhỏ để viết nhận định nghiên cứu.

## 5. Câu hỏi nhóm tự trả lời sau khi chạy train thật

- Mean và median chênh bao nhiêu và theo hướng nào?
- Skewness mang dấu gì? Mức độ nào cần mô tả thận trọng?
- Khoảng Q1–Q3 cho thấy 50% quan sát trung tâm nằm ở đâu?
- Các giờ nhu cầu cao có làm mean thay đổi so với median không?
- Bằng chứng này gợi ý gì cho MAE/RMSE và mô hình, nhưng chưa đủ để quyết định gì?

Nhóm điền nhận định vào notebook bằng lời của mình. Chưa chuyển B2 cho đến khi B1 chạy thành công và được review.

