#  Dự án: Dự đoán mức độ rủi ro thai sản bằng Machine Learning

##  Giới thiệu

Đồ án này tập trung vào việc xây dựng một hệ thống **xử lý dữ liệu và dự đoán mức độ rủi ro thai sản** (thấp, trung bình, cao) dựa trên các thông số sức khỏe của phụ nữ mang thai.

Trọng tâm chính của đề tài không chỉ nằm ở việc áp dụng mô hình học máy, mà còn ở **quá trình tiền xử lý dữ liệu đầu vào**, nhằm đảm bảo dữ liệu đạt chất lượng tốt nhất trước khi đưa vào huấn luyện. Đây là yếu tố quan trọng giúp cải thiện độ chính xác và độ tin cậy của mô hình.

---

##  Mục tiêu

* Làm sạch và chuẩn hóa dữ liệu đầu vào
* Xử lý dữ liệu thiếu, nhiễu và không nhất quán
* Trích xuất và lựa chọn đặc trưng phù hợp
* Xây dựng mô hình phân loại mức độ rủi ro thai sản
* Đánh giá hiệu năng mô hình

---

##  Mô tả dữ liệu

Dữ liệu sử dụng trong đồ án bao gồm các thuộc tính liên quan đến sức khỏe của bà bầu, ví dụ:

* Tuổi
* Huyết áp
* Mức đường huyết
* Nhịp tim
* Các chỉ số y tế liên quan khác

Biến mục tiêu (label):

* **Low Risk** – Rủi ro thấp
* **Mid Risk** – Rủi ro trung bình
* **High Risk** – Rủi ro cao

---

##  Quy trình thực hiện

### 1. Tiền xử lý dữ liệu

* Làm sạch dữ liệu (loại bỏ giá trị lỗi, trùng lặp)
* Xử lý dữ liệu thiếu (missing values)
* Chuẩn hóa và scale dữ liệu
* Mã hóa dữ liệu (nếu cần)

### 2. Phân tích dữ liệu

* Thống kê mô tả
* Phân tích mối quan hệ giữa các thuộc tính

### 3. Xây dựng mô hình

Áp dụng các thuật toán học máy cho bài toán phân loại:

* Logistic Regression
* Support Vector Machine (SVM)
* Naive Bayes
* Các mô hình khác (nếu có)

### 4. Đánh giá mô hình

* Accuracy
* Precision, Recall, F1-score
* Confusion Matrix

---

## 📈 Kết quả mong đợi

* Xây dựng được mô hình có khả năng dự đoán mức độ rủi ro với độ chính xác cao
* Chứng minh được tầm quan trọng của bước tiền xử lý dữ liệu
* So sánh hiệu năng giữa các mô hình

---

##  Ý nghĩa

Đề tài có ý nghĩa thực tiễn trong việc:

* Hỗ trợ đánh giá sơ bộ tình trạng sức khỏe thai sản
* Giúp phát hiện sớm các trường hợp có nguy cơ cao
* Góp phần hỗ trợ các hệ thống y tế thông minh

---

##  Tác giả

* Trần Chí Hiếu
