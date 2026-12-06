# Colab Compact Benchmark Reports (`results/colab_reports/`)

Đặt các file kết quả gọn được **Cell 8** của `notebooks/mgdan_colab_benchmarks.ipynb` tự động tải về (`latest_summary.md` và `latest_summary.json`) vào thư mục này.

Agent sẽ đọc trực tiếp `results/colab_reports/latest_summary.md` (~2–4 KB, < 1,000 token) để phân tích toàn bộ 4 miền thực nghiệm thay vì đọc file `.ipynb` dung lượng lớn.
