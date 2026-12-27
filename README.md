# Anime Semantic Search (Hugging Face + FAISS + Gradio)

Ứng dụng tìm kiếm Anime theo mô tả cốt truyện (Semantic Search).

## Pipeline

```text
[Offline - Google Colab]
Tenrai API (Top Anime + Reviews)
  -> Làm sạch & lưu JSONL → Push HF Hub (top-anime-reviews)
  -> Filter + Explode Reviews → Ghép cột text
  -> multi-qa-mpnet-base-dot-v1 (CLS Pooling, 768-dim)
  -> Push HF Hub (top-anime-reviews-embeddings)

[Online - Local CPU/Web Demo]
Load bảng Precomputed Embeddings -> Dựng FAISS Index (Inner Product)
  -> Mã hóa câu truy vấn -> Tìm kiếm + Khử trùng theo mal_id -> Hiển thị qua Gradio
```

## Datasets trên Hugging Face Hub

* Dữ liệu gốc đã làm sạch: [top-anime-reviews](https://huggingface.co/datasets/voducnhan/top-anime-reviews)
* Dữ liệu kèm vector Embeddings: [top-anime-reviews-embeddings](https://huggingface.co/datasets/voducnhan/top-anime-reviews-embeddings)

## Cách chạy dự án

```bash
# Tạo và kích hoạt môi trường ảo
python -m venv .venv
.venv\Scripts\activate

# Cài đặt thư viện
pip install -r requirements.txt

# Chạy giao diện
python app.py
```