
# Báo cáo Benchmark: Đánh giá 4 Mô hình Jev-like trong vai trò Reranker cho RAG (So sánh với BGE và Jina)

## 1. Phạm vi Benchmark & Thiết lập Thực nghiệm

* **Dataset:** BEIR SciFact.
* **Quy mô thực nghiệm:** **20 candidates từ BM25** và **10 queries cho mỗi mô hình** (đảm bảo tính công bằng trên cùng một candidate pool).
* **Mục tiêu:** Đánh giá khả năng reranking zero-shot của 4 Jev-like decision models (`Laya`, `Kev`, `NanoJev`, `SemIf-OpenJev`) so với 2 baselines phổ biến (`BAAI/bge-reranker-v2-m3`, `jinaai/jina-reranker-v3`).

---

## 2. Model Inspection

| Model                        | Checkpoint                   | Backbone                    | Params |  Size  | Context | Local Support       |
| :--------------------------- | :--------------------------- | :-------------------------- | :----: | :----: | :------: | :------------------ |
| **BM25 only**          | N/A (Thuật toán từ khóa) | BM25 Okapi                  |   0   |  0 MB  | Vô hạn | Local (CPU)         |
| **Laya**               | `convaiinnovations/laya`   | ModernBERT-large            |  421M  | 846 MB |   512   | Local (CPU/GPU)     |
| **Kev**                | `jaredpalmer/kev-0.8b`     | Qwen3.5-0.8B + LoRA         |  753M  | 1.5 GB |    8k    | Local (CPU/GPU/MLX) |
| **NanoJev**            | `C-Tianyu/NanoJev`         | Qwen3-0.6B + Decision Head  |  596M  | 2.4 GB |    8k    | Local (CPU/GPU)     |
| **SemIf-OpenJev**      | `Qwen/Qwen3-0.6B`          | Qwen3-0.6B CausalLM         |  596M  | 1.2 GB |    4k    | Local (CPU/GPU)     |
| **BGE-reranker-v2-m3** | `BAAI/bge-reranker-v2-m3`  | XLM-RoBERTa Cross-Encoder   |  567M  | 1.1 GB |    8k    | Local (CPU/GPU)     |
| **Jina-reranker-v3**   | `jinaai/jina-reranker-v3`  | Qwen3 + Causal Ranking Head |  596M  | 1.2 GB |   131k   | Local (CPU/GPU)     |

---

## 3. Bảng so sánh tổng hợp (Đo trên 10 queries, 20 candidates/query)

| Model                                   |         Params |        RAM (MB) |      P50 (ms) |      P95 (ms) |        Recall@10 |           MRR@10 |          nDCG@10 |
| :-------------------------------------- | -------------: | --------------: | ------------: | ------------: | ---------------: | ---------------: | ---------------: |
| **Jina-reranker-v3**              |           596M |         2,654.8 |      84,714.3 |     107,686.1 |           0.8167 | **0.7625** | **0.7590** |
| **Kev** *(Jev Model)*           |           753M |         4,815.9 |      64,539.4 |      76,202.7 |           0.8167 | **0.7083** | **0.7160** |
| **BGE-reranker-v2-m3**            |           567M | **679.0** |      44,272.2 |      44,477.6 | **0.8667** |           0.6750 |           0.7107 |
| **BM25 only** *(Baseline)*      |              0 |   **0.0** | **0.0** | **0.0** | **0.8667** |           0.6417 |           0.6838 |
| **Laya** *(Jev Model)*          | **421M** |         1,915.4 |      61,344.6 |      63,288.9 |           0.6667 |           0.2567 |           0.3487 |
| **SemIf-OpenJev** *(Jev Model)* |           596M |         2,640.2 |      58,356.8 |      67,573.1 |           0.5167 |           0.2525 |           0.3096 |
| **NanoJev** *(Jev Model)*       |           596M |         2,646.5 |      37,593.3 |      40,718.2 |           0.3333 |           0.0978 |           0.1423 |

---

## 4. Ứng dụng thực tế: Model nào có thể thay thế Reranking trong trường hợp nào?

1. **Thay thế Reranker truyền thống (BGE) khi cần độ chính xác cao nhất:**

   * **Chọn: `Kev` (hoặc `Jina`)**
   * **Trường hợp áp dụng:** Các pipeline RAG ưu tiên độ chuẩn xác của câu trả lời, chạy trên server có GPU hoặc máy có RAM $\ge$ 8GB.
   * **Lý do:** Kev là mô hình Jev-like duy nhất vượt qua mốc BM25 gốc và đánh bại cả BGE-reranker. Cơ chế phán đoán nhị phân `noul` của Kev phân biệt được luận điểm đúng/sai trong văn bản khoa học.
2. **Hệ thống Production cần tối ưu bộ nhớ và độ ổn định:**

   * **Chọn: `BGE-reranker-v2-m3`**
   * **Trường hợp áp dụng:** Môi trường sản xuất cần phục vụ đồng thời nhiều người dùng, tài nguyên RAM giới hạn.
   * **Lý do:** Footprint RAM nhẹ nhất (679 MB, nhẹ hơn Kev 7 lần), tốc độ suy luận nhanh hơn Kev 31%, chất lượng ranking vẫn vượt trội so với BM25.
3. **Môi trường Edge / Pure-CPU / Throughput cực cao:**

   * **Chọn: `BM25 only` (Không dùng thêm reranker)**
   * **Trường hợp áp dụng:** Chạy trực tiếp trên máy trạm văn phòng, thiết bị biên, hoặc hệ thống cần độ trễ phản hồi tính bằng mili-giây.
   * **Lý do:** BM25 hoàn toàn miễn phí tài nguyên (0 ms, 0 RAM) mà vẫn đạt nDCG@10 = 0.6838. Trên CPU yếu, việc chạy các model neural tốn 40–80 giây/câu là không kinh tế.
4. **Trường hợp với Laya, NanoJev, SemIf-OpenJev:**

   * **Khuyến nghị: KHÔNG DÙNG làm Reranker zero-shot.**
   * **Lý do:** Cả 3 model làm xáo trộn thứ tự đúng của BM25, khiến điểm nDCG giảm từ 50% đến 80%. Chỉ nên dùng khi các model này được huấn luyện/fine-tune riêng trên dữ liệu ranking của miền cụ thể.

---

## 5. Suy luận: Có cần thiết phải test thêm Vòng 2 (Thay thế Search / Retrieval) không?

**Kết luận: KHÔNG CẦN THIẾT và KHÔNG KHẢ THI** vì:

1. **Lệch pha kiến trúc:** Các Jev models là *Decision Models* (nhận cặp `[Query, Doc]` để tính xác suất), không phải *Bi-Encoder* (không thể trích xuất vector embedding để index vào Vector Database như FAISS/Chroma).
2. **Quá tải tính toán:** Để tìm kiếm trên 5,183 văn bản của SciFact mà không dùng BM25/Vector Search, mô hình phải chạy hơn 5,000 lần suy luận/query $\rightarrow$ tốn **~4.6 giờ cho duy nhất 1 câu hỏi trên CPU**.
3. **Chất lượng:** 3/4 mô hình (Laya, NanoJev, SemIf) đã thất bại ngay trong không gian hẹp (20 văn bản), chắc chắn sẽ thất bại hoàn toàn khi tìm kiếm trên không gian lớn 5,183 văn bản.
