import faiss
import gradio as gr
import pandas as pd
import torch
from datasets import load_dataset
from transformers import AutoModel, AutoTokenizer

DATASET_ID = "voducnhan/top-anime-reviews-embeddings"
MODEL_CKPT = "sentence-transformers/multi-qa-mpnet-base-dot-v1"

print("Đang tải dataset và dựng FAISS Index...")
dataset = load_dataset(DATASET_ID, split="train")
dataset.add_faiss_index(column="embeddings", metric_type=faiss.METRIC_INNER_PRODUCT)

print("Đang tải Embedding Model...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL_CKPT)
model = AutoModel.from_pretrained(MODEL_CKPT).to(device)
model.eval()
print(f"Khởi động xong! Đang chạy trên: {device}")

def cls_pooling(model_output):
    return model_output.last_hidden_state[:, 0]


def get_embeddings(text_list):
    encoded_input = tokenizer(
        text_list, padding=True, truncation=True, return_tensors="pt"
    )
    encoded_input = {k: v.to(device) for k, v in encoded_input.items()}
    with torch.no_grad():
        model_output = model(**encoded_input)
    return cls_pooling(model_output)


def search_anime(query, top_k=5):
    if not query or not query.strip():
        return "Hãy nhập mô tả cốt truyện bạn muốn tìm."

    top_k = int(top_k)
    fetch_k = min(top_k * 4, len(dataset))

    # 1. Biến câu mô tả thành vector 768 chiều
    query_embedding = get_embeddings([query]).cpu().numpy()

    # 2. Tìm dư trên FAISS và lọc trùng theo mal_id
    scores, samples = dataset.get_nearest_examples(
        "embeddings", query_embedding, k=fetch_k
    )
    samples_df = pd.DataFrame.from_dict(samples)
    samples_df["scores"] = scores
    samples_df.sort_values("scores", ascending=False, inplace=True)
    unique_df = samples_df.drop_duplicates(subset=["mal_id"], keep="first").head(top_k)

    # 3. Định dạng từng bộ phim thành khối Markdown dễ đọc
    results = []
    for idx, (_, row) in enumerate(unique_df.iterrows(), start=1):
        title_en = f" ({row['title_english']})" if row.get("title_english") else ""
        genres = ", ".join(row["genres"]) if row.get("genres") else "N/A"
        synopsis = (row["synopsis"] or "")[:260]

        card = (
            f"### {idx}. [{row['title']}{title_en}]({row['url']})\n"
            f"**Inner Product Score:** `{row['scores']:.2f}` | **Thể loại:** {genres}\n\n"
            f"{synopsis}...\n"
        )
        results.append(card)

    return "\n---\n".join(results)

demo = gr.Interface(
    fn=search_anime,
    inputs=[
        gr.Textbox(
            label="Mô tả cốt truyện Anime (tiếng Anh)",
            placeholder="Ví dụ: Two brothers use alchemy to bring back their dead mother...",
            lines=3,
        ),
        gr.Slider(
            minimum=1,
            maximum=10,
            value=5,
            step=1,
            label="Số lượng phim trả về (Top K)",
        ),
    ],
    outputs=gr.Markdown(label="Kết quả gợi ý"),
    title="Anime Semantic Search (Hugging Face + FAISS)",
    description="Tìm kiếm trong Top 200 Anime theo ý nghĩa cốt truyện bằng `multi-qa-mpnet-base-dot-v1` và FAISS.",
    examples=[
        ["Two brothers try to bring their dead mother back to life using alchemy", 5],
        ["A mad scientist builds a microwave that sends text messages to the past", 5],
        ["A genius high school student finds a notebook that kills anyone whose name is written in it", 5],
    ],
)

if __name__ == "__main__":
    demo.launch()