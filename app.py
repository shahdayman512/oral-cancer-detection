import os
import json
import functools
import numpy as np
import gradio as gr
import plotly.graph_objects as go
from PIL import Image
import tensorflow as tf

MODEL_PATH    = "models/oral_cancer_best_model.keras"
METADATA_PATH = "models/model_metadata.json"
IMG_SIZE      = (224, 224)

@functools.lru_cache(maxsize=1)
def load_model_and_metadata():
    model    = tf.keras.models.load_model(MODEL_PATH)
    with open(METADATA_PATH, "r") as f:
        metadata = json.load(f)
    return model, metadata


def preprocess_image(pil_img):
    img = pil_img.convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def predict(image):
    if image is None:
        return "Please upload an image.", None, None

    model, metadata = load_model_and_metadata()
    threshold       = metadata.get("optimal_threshold", 0.5)
    class_indices   = metadata["class_indices"]
    class_names     = {v: k for k, v in class_indices.items()}

    img_array = preprocess_image(image)
    proba     = float(model.predict(img_array, verbose=0)[0][0])

    predicted_idx   = int(proba >= threshold)
    predicted_label = class_names[predicted_idx]
    confidence      = proba if predicted_idx == 1 else 1 - proba

    result_text = (
        f"Prediction: {predicted_label.replace('_', ' ').title()}\n"
        f"Confidence: {confidence:.2%}\n"
        f"Threshold used: {threshold:.2f}"
    )

    # Probability bar chart
    prob_fig = go.Figure(data=[
        go.Bar(
            x=list(class_names.values()),
            y=[1 - proba, proba],
            marker_color=["#2A9D8F", "#E63946"],
            text=[f"{(1-proba):.2%}", f"{proba:.2%}"],
            textposition="auto"
        )
    ])
    prob_fig.update_layout(
        title="Class Probabilities",
        yaxis=dict(range=[0, 1], title="Probability"),
        xaxis_title="Class",
        template="plotly_white",
        height=300
    )

    # Confidence gauge
    gauge_fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=confidence * 100,
        number={"suffix": "%"},
        title={"text": f"Confidence — {predicted_label.replace('_', ' ').title()}"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#E63946" if predicted_label == "cancerous" else "#2A9D8F"},
            "steps": [
                {"range": [0, 50],  "color": "#f0f0f0"},
                {"range": [50, 80], "color": "#ffe0e0"},
                {"range": [80, 100],"color": "#ffcccc"}
            ],
            "threshold": {"line": {"color": "black", "width": 3}, "thickness": 0.75, "value": 80}
        }
    ))
    gauge_fig.update_layout(height=280, template="plotly_white")

    return result_text, prob_fig, gauge_fig


with gr.Blocks(theme=gr.themes.Soft(), title="Oral Cancer Detection") as demo:
    gr.HTML("""
    <style>
    .gradio-container { animation: fadeIn 0.6s ease-in; }
    @keyframes fadeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
    .result-box { transition: all 0.3s ease; border-radius: 8px; }
    </style>
    """)

    gr.Markdown("""
    # Oral Cancer Detection
    **Computer Vision — Binary Classification**  
    Upload an oral tissue image to classify it as *Cancerous* or *Non-Cancerous*.  
    Model: EfficientNetB0 fine-tuned on the [Oral Cancer Images Dataset](https://www.kaggle.com/datasets/muhammadatef/oral-cancer-images-for-classification).
    """)

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="pil", label="Upload Oral Tissue Image")
            predict_btn = gr.Button("Run Detection", variant="primary")

        with gr.Column(scale=2):
            result_text   = gr.Textbox(label="Detection Result", lines=4, elem_classes=["result-box"])
            prob_plot     = gr.Plot(label="Class Probabilities")
            gauge_plot    = gr.Plot(label="Confidence Gauge")

    predict_btn.click(
        fn=predict,
        inputs=[image_input],
        outputs=[result_text, prob_plot, gauge_plot]
    )

    gr.Markdown("---")
    gr.Markdown("""
    **Disclaimer:** This tool is for research and educational purposes only. It is not a substitute for professional medical diagnosis.
    """)

if __name__ == "__main__":
    demo.launch()
