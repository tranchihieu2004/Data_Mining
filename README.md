# Maternal Health Risk Prediction

Phân loại mức độ rủi ro thai sản (**low / mid / high risk**) từ 6 chỉ số sức khỏe, gồm pipeline xử lý dữ liệu, so sánh mô hình và web app Flask.

Đồ án môn **Khai khoáng dữ liệu**, Trường Công nghệ Thông tin & Truyền thông, Đại học Cần Thơ. Giảng viên hướng dẫn: TS. Lưu Tiến Đạo.

## Kết quả chính

Theo báo cáo cuối khóa (07/2025), mô hình được chọn là **Random Forest**:

| Mô hình cuối | Giá trị |
|---|---|
| Tham số | `n_estimators=100`, `max_depth=4`, `min_samples_split=2`, `min_samples_leaf=1`, `random_state=42` |
| Dữ liệu | 588 dòng đã cân bằng, chia 70/30 stratified |
| Accuracy (177 dòng test) | **0.8983** |
| Precision / Recall / F1 | 0.909 / 0.898 / 0.899 |

Đây là đồ án học tập, **không dùng để chẩn đoán hay quyết định y tế**.

> Các số ở mục 5 và 6 lấy từ báo cáo. File dữ liệu cân bằng dùng khi làm báo cáo không còn trong dự án (bước cân bằng không đặt seed), nên chạy lại code sẽ cho số hơi khác.

## 1. Chạy nhanh

Dùng Python 3.12.

```bash
# Web app
pip install -r requirements.txt
python -m app                      # http://localhost:5000
gunicorn app:app                   # khi triển khai

# Tái lập dữ liệu và kết quả (nên dùng virtualenv riêng)
pip install -r requirements-train.txt
python run_pipeline.py             # dùng model đã lưu
python run_pipeline.py --retrain   # train lại thêm các model thử nghiệm
```

## 2. Cấu trúc thư mục

```text
.
├── README.md
├── requirements.txt            Thư viện cho web app
├── requirements-train.txt      Thư viện cho pipeline, train, đánh giá
├── Procfile                    Lệnh chạy web: gunicorn app:app
├── run_pipeline.py             Chạy toàn bộ pipeline theo thứ tự
├── docs/                       Báo cáo và slide (chỉ lưu trên máy, không đưa lên git)
│
├── app/                        Web app Flask
│   ├── __init__.py             Nạp model, xử lý form, trả kết quả
│   ├── __main__.py             Cho phép chạy: python -m app
│   ├── templates/index.html    Form nhập liệu, đổi °C sang °F
│   └── static/style.css        Giao diện
│
├── src/
│   ├── config.py               Đường dẫn, tên cột, nhãn, seed
│   ├── data/
│   │   ├── filter_data.py      Bước 1: chuẩn hóa nhãn, lọc giá trị vô lý
│   │   ├── clean_data.py       Bước 2: bỏ trùng, bỏ ngoại lai IQR, chỉnh nhãn
│   │   ├── balance_data.py     Bước 3: sinh thêm mẫu mid/high risk
│   │   └── split_data.py       Chia train/validation/test
│   ├── models/
│   │   ├── train_final_model.py   Train lại model cuối và đối chiếu với bản đã lưu
│   │   └── train_experiments.py   KNN, Naive Bayes, Random Forest, MLP, Logistic Regression
│   ├── evaluation/
│   │   ├── evaluate_models.py     Metric, ma trận nhầm lẫn, ensemble
│   │   └── robustness_checks.py   Kiểm tra dòng trùng, mẫu sinh, cross-validation
│   └── reports/data_report.py     Thống kê và biểu đồ dữ liệu
│
├── data/
│   ├── raw/
│   │   ├── uci_maternal_health_risk.csv     Bộ gốc từ UCI (1014 dòng)
│   │   └── maternal_health_risk_dirty.csv   Bản đồ án dùng, có lỗi để làm sạch
│   ├── processed/
│   │   ├── 01_filtered.csv                  Sau bước 1 (959)
│   │   ├── 02_cleaned.csv                   Sau bước 2 (280)
│   │   └── 03_balanced.csv                  Sau bước 3 (588)
│   └── splits/                              final_{train,test}, experiments_{train,val,test}
│
├── models/
│   ├── final/                  random_forest.pkl, scaler.pkl (web app dùng)
│   └── experiments/            knn, naive_bayes, random_forest, mlp, scaler, label_encoder
│
└── results/
    ├── data/                   Bảng head, info, describe, phân bố nhãn, luật lọc, IQR, split
    ├── models/                 Kết quả khi chạy code trong src/
    ├── course_report/          Bảng kết quả theo báo cáo cuối khóa
    └── figures/
        ├── report/             Biểu đồ theo báo cáo cuối khóa
        ├── data/               Phân bố nhãn, histogram, boxplot, tương quan, PCA
        ├── models/             Ma trận nhầm lẫn, độ quan trọng thuộc tính
        └── tuning/             Đường cong chọn tham số, quá trình train MLP
```

## 3. Dữ liệu

**Nguồn:** [Maternal Health Risk, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/863/maternal+health+risk), tác giả Marzia Ahmed, giấy phép CC BY 4.0, DOI [10.24432/C5DP5D](https://doi.org/10.24432/C5DP5D). Trang UCI ghi 1013 mẫu; file tải về có 1014 dòng.

| Thuộc tính | Ý nghĩa | Đơn vị |
|---|---|---|
| `Age` | Tuổi | năm |
| `SystolicBP` | Huyết áp tâm thu | mmHg |
| `DiastolicBP` | Huyết áp tâm trương | mmHg |
| `BS` | Đường huyết | mmol/L |
| `BodyTemp` | Nhiệt độ cơ thể | **°F** |
| `HeartRate` | Nhịp tim | nhịp/phút |
| `RiskLevel` | Nhãn: low risk, mid risk, high risk | |

### Bản đồ án dùng khác bộ UCI ở đâu

`maternal_health_risk_dirty.csv` được đối chiếu từng dòng với bộ UCI. Nó có thêm cột `Sex` và một số lỗi để thực hành làm sạch (cột `Name` trong file làm việc ban đầu đã được bỏ):

| column               |   cells_changed |
|:---------------------|----------------:|
| Age                  |               1 |
| SystolicBP           |               3 |
| DiastolicBP          |               0 |
| BS                   |               0 |
| BodyTemp             |               0 |
| HeartRate            |               0 |
| RiskLevel (spelling) |               5 |
| RiskLevel (meaning)  |               0 |

Thay đổi về ô: một `Age` 55 thành 550, ba `SystolicBP` bị để trống, năm nhãn viết thành `HIGH` hoặc `low` (nghĩa không đổi).

### Dữ liệu trước xử lý

`df.head()`:

| RiskLevel   |   Age |   SystolicBP |   DiastolicBP |   BS | Sex    |   BodyTemp |   HeartRate |
|:------------|------:|-------------:|--------------:|-----:|:-------|-----------:|------------:|
| high risk   |    25 |          130 |            80 | 15   | Female |         98 |          86 |
| high risk   |    35 |          140 |            90 | 13   | nan    |         98 |          70 |
| high risk   |    29 |           90 |            70 |  8   | nan    |        100 |          80 |
| high risk   |    30 |          140 |            85 |  7   | nan    |         98 |          70 |
| low risk    |    35 |          120 |            60 |  6.1 | nan    |         98 |          76 |

Kiểu dữ liệu và missing value:

|             | dtype   |   missing |   missing_pct |   unique |
|:------------|:--------|----------:|--------------:|---------:|
| RiskLevel   | str     |         0 |          0    |        5 |
| Age         | int64   |         0 |          0    |       51 |
| SystolicBP  | float64 |         3 |          0.3  |       19 |
| DiastolicBP | int64   |         0 |          0    |       16 |
| BS          | float64 |         0 |          0    |       29 |
| Sex         | str     |      1010 |         99.61 |        2 |
| BodyTemp    | float64 |         0 |          0    |        8 |
| HeartRate   | int64   |         0 |          0    |       16 |

`df.describe()`:

|             |   count |    mean |    std |   min |   25% |   50% |   75% |   max |
|:------------|--------:|--------:|-------:|------:|------:|------:|------:|------:|
| Age         |    1014 |  30.36  | 21.16  |    10 |  19   |  26   |    39 |   550 |
| SystolicBP  |    1011 | 113.2   | 18.42  |    70 | 100   | 120   |   120 |   160 |
| DiastolicBP |    1014 |  76.46  | 13.89  |    49 |  65   |  80   |    90 |   100 |
| BS          |    1014 |   8.726 |  3.294 |     6 |   6.9 |   7.5 |     8 |    19 |
| BodyTemp    |    1014 |  98.67  |  1.371 |    98 |  98   |  98   |    98 |   103 |
| HeartRate   |    1014 |  74.3   |  8.089 |     7 |  70   |  76   |    80 |    90 |

## 4. Tiền xử lý

![Phân bố nhãn](results/figures/data/class_distribution.png)

### Bước 1: lọc (`filter_data.py`), 1014 → 959 dòng

Đưa nhãn về chữ thường, bỏ dòng `male`, bỏ cột `Sex`, giữ giá trị trong khoảng hợp lý.

| rule                          |   rows |
|:------------------------------|-------:|
| Sex = male                    |      1 |
| Age outside [12, 55]          |     49 |
| SystolicBP outside [70, 200]  |      0 |
| SystolicBP missing            |      3 |
| DiastolicBP outside [40, 130] |      0 |
| BS outside [2, 20]            |      0 |
| BodyTemp outside [80, 110]    |      0 |
| HeartRate outside [40, 170]   |      2 |
| total rows removed            |     55 |

### Bước 2: làm sạch (`clean_data.py`), 959 → 280 dòng

1. Bỏ dòng trùng: 959 → 423.
2. Bỏ ngoại lai theo IQR (1.5×IQR): 423 → 280.

| feature     |   q1 |    q3 |   lower |   upper |   rows_outside |
|:------------|-----:|------:|--------:|--------:|---------------:|
| Age         | 19   |  35   |    -5   |    59   |              0 |
| SystolicBP  | 90   | 120   |    45   |   165   |              0 |
| DiastolicBP | 65   |  90   |    27.5 |   127.5 |              0 |
| BS          |  6.9 |   7.9 |     5.4 |     9.4 |             64 |
| BodyTemp    | 98   |  98   |    98   |    98   |             95 |
| HeartRate   | 70   |  80   |    55   |    95   |              0 |

3. Chỉnh nhãn: chỉ đổi khi K-Means (k=3) và luật chấm điểm cùng đồng ý, và điểm nằm gần tâm cụm. Có 5 nhãn đổi từ mid sang low.

### Bước 3: cân bằng (`balance_data.py`), 280 → 588 dòng

Sinh mẫu mid/high bằng cách tăng giá trị của một mẫu thật trong ngưỡng riêng từng lớp (không phải SMOTE).

| class     |   real |   synthetic |   synthetic_pct |
|:----------|-------:|------------:|----------------:|
| low risk  |    196 |           0 |             0   |
| mid risk  |     60 |         136 |            69.4 |
| high risk |     24 |         172 |            87.8 |

`03_balanced.csv` được tạo lúc đầu không có seed nên không tái lập được từng bit; file được giữ nguyên vì các model thử nghiệm đã train trên nó. `balance_data.py` chạy với seed 42 và ghi ra file riêng.

### Phân bố nhãn qua từng bước

| step         |   low risk |   mid risk |   high risk |   total |
|:-------------|-----------:|-----------:|------------:|--------:|
| raw          |        406 |        336 |         272 |    1014 |
| filtered     |        379 |        319 |         261 |     959 |
| deduplicated |        217 |        101 |         105 |     423 |
| iqr          |        191 |         65 |          24 |     280 |
| relabelled   |        196 |         60 |          24 |     280 |
| balanced     |        196 |        196 |         196 |     588 |

### Dữ liệu sau xử lý

| stage      |   rows |   columns |   missing_cells |   duplicate_rows |
|:-----------|-------:|----------:|----------------:|-----------------:|
| 0_uci      |   1014 |         7 |               0 |              562 |
| 1_raw      |   1014 |         8 |            1013 |              553 |
| 2_filtered |    959 |         7 |               0 |              536 |
| 3_cleaned  |    280 |         7 |               0 |                3 |
| 4_balanced |    588 |         7 |               0 |                3 |

`df.head()` của `03_balanced.csv`:

| RiskLevel   |   Age |   SystolicBP |   DiastolicBP |   BS |   BodyTemp |   HeartRate |
|:------------|------:|-------------:|--------------:|-----:|-----------:|------------:|
| low risk    |    35 |          120 |            60 | 6.1  |         98 |          76 |
| low risk    |    23 |           90 |            60 | 7.01 |         98 |          76 |
| low risk    |    25 |          110 |            89 | 7.01 |         98 |          77 |
| low risk    |    15 |          120 |            80 | 7.01 |         98 |          70 |
| low risk    |    21 |           90 |            65 | 7.5  |         98 |          76 |

`df.describe()`:

|             |   count |    mean |    std |   min |   25% |    50% |    75% |   max |
|:------------|--------:|--------:|-------:|------:|------:|-------:|-------:|------:|
| Age         |     588 |  30.08  | 10.17  |    12 |  23   |  28.5  |  36    |  55   |
| SystolicBP  |     588 | 123.1   | 21.71  |    70 | 110   | 120    | 138    | 170   |
| DiastolicBP |     588 |  83.53  | 15.69  |    49 |  70   |  84    |  93    | 115   |
| BS          |     588 |   9.274 |  2.44  |     6 |   7.2 |   8.35 |  11.03 |  16.2 |
| BodyTemp    |     588 |  99.73  |  2.1   |    98 |  98   |  99.15 | 100.7  | 105.5 |
| HeartRate   |     588 |  75.97  |  7.476 |    60 |  70   |  76    |  82    |  95   |

Sau `StandardScaler` (5 dòng đầu):

|     Age |   SystolicBP |   DiastolicBP |      BS |   BodyTemp |   HeartRate |
|--------:|-------------:|--------------:|--------:|-----------:|------------:|
|  0.4842 |      -0.1450 |       -1.5005 | -1.3020 |    -0.8224 |      0.0039 |
| -0.6972 |      -1.5279 |       -1.5005 | -0.9288 |    -0.8224 |      0.0039 |
| -0.5003 |      -0.6059 |        0.3488 | -0.9288 |    -0.8224 |      0.1377 |
| -1.4848 |      -0.1450 |       -0.2251 | -0.9288 |    -0.8224 |     -0.7993 |
| -0.8941 |      -1.5279 |       -1.1817 | -0.7278 |    -0.8224 |      0.0039 |

| Histogram dữ liệu thô | Histogram dữ liệu cân bằng |
|---|---|
| ![raw](results/figures/data/histograms_raw.png) | ![balanced](results/figures/data/histograms_balanced.png) |

![Boxplot theo lớp](results/figures/data/boxplots_by_class.png)

![Tương quan](results/figures/data/correlation.png)

![PCA](results/figures/data/pca_balanced.png)

## 5. Tập train / validation / test

| Tập | Số dòng | Ghi chú |
|---|---:|---|
| Train | 411 | 70%, stratified, `random_state=42` |
| Validation | 20% của train | Chỉ MLP dùng, cho early stopping |
| Test | 177 | 30%, 59 dòng mỗi lớp |

Dữ liệu được chuẩn hóa bằng `StandardScaler`. Thư mục `data/splits/` chứa các tập chia mà code trong `src/` đang dùng.

## 6. Mô hình và kết quả

| Mô hình | Cấu hình |
|---|---|
| KNN | k=15 (thử k từ 3 đến 29), khoảng cách Euclidean |
| Naive Bayes | GaussianNB |
| Random Forest | 100 cây, `max_depth=4`, `min_samples_split=2`, `min_samples_leaf=1` |
| MLP | 128-64-32-3, BatchNorm, Dropout 0.3/0.2/0.1, Adam 0.001, batch 42, tối đa 300 epoch, patience 40 |

### So sánh mô hình

| Mô hình | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| **Random Forest** | **0.8983** | 0.909 | 0.898 | 0.899 |
| KNN | 0.8814 | 0.892 | 0.881 | 0.881 |
| MLP | 0.8701 | 0.882 | 0.870 | 0.870 |
| Naive Bayes | 0.8418 | 0.882 | 0.842 | 0.844 |

Random Forest được chọn vì accuracy cao nhất và ít nhầm mid risk thành low risk hơn. Lỗi chủ yếu của cả bốn mô hình là nhầm mid risk thành low risk.

### Random Forest theo từng lớp

| Lớp | Precision | Recall | F1 |
|---|---:|---:|---:|
| high risk | 1.00 | 0.96 | 0.98 |
| low risk | 0.78 | 0.94 | 0.86 |
| mid risk | 0.93 | 0.78 | 0.85 |

### Ma trận nhầm lẫn

| Random Forest | KNN |
|---|---|
| ![rf](results/figures/report/rf_confusion.png) | ![knn](results/figures/report/knn_confusion.png) |

| MLP | Naive Bayes |
|---|---|
| ![mlp](results/figures/report/mlp_confusion.png) | ![nb](results/figures/report/naive_bayes_confusion.png) |

### Chọn tham số

| KNN: k | Random Forest: n_estimators |
|---|---|
| ![k](results/figures/report/knn_k_selection.png) | ![n](results/figures/report/rf_n_estimators.png) |

| Random Forest: max_depth | Random Forest: min_samples_split |
|---|---|
| ![depth](results/figures/report/rf_max_depth.png) | ![split](results/figures/report/rf_min_samples_split.png) |

| Random Forest: min_samples_leaf | Quá trình huấn luyện MLP |
|---|---|
| ![leaf](results/figures/report/rf_min_samples_leaf.png) | ![mlp](results/figures/report/mlp_training.png) |

### Độ quan trọng của thuộc tính

`SystolicBP` và `BodyTemp` ảnh hưởng nhiều nhất.

![importance](results/figures/report/rf_feature_importance.png)

## 7. Web app

Nhập 6 chỉ số (nhiệt độ chọn °C hoặc °F), app chuẩn hóa rồi dự đoán High / Low / Mid Risk. Bản triển khai trên Render: <https://data-mining-project-kskq.onrender.com/>

File model app đang dùng (`models/final/`) là Random Forest 90 cây, `max_depth=13`, train trên 959 dòng sau bước lọc, khác cấu hình với mô hình ở mục 6.

## 8. Hạn chế

- Tập dữ liệu chưa đủ lớn và đa dạng để đại diện cho các trường hợp thai kỳ thực tế.
- Chỉ dùng các chỉ số cơ bản, chưa có tiền sử bệnh, lối sống hay chỉ số sinh hóa.
- Mô hình chưa được thử nghiệm trong môi trường lâm sàng.

## 9. Hướng phát triển

- Thu thập thêm dữ liệu từ nhiều bệnh viện và khu vực.
- Bổ sung đặc trưng: bệnh nền, lối sống, hemoglobin, protein niệu.
- Thử nghiệm cùng bác sĩ trong môi trường lâm sàng.
- Giải thích đóng góp của từng chỉ số trong kết quả dự đoán.

## Tác giả

**Trần Chí Hiếu**: nghiên cứu phương pháp, thiết kế mô hình huấn luyện, viết code chuẩn hóa dữ liệu (đồ án nhóm 3 sinh viên).
