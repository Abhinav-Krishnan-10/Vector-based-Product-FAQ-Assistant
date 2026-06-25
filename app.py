import gradio as gr
import pandas as pd
import numpy as np
import faiss
import os
from sentence_transformers import SentenceTransformer

# Custom CSS for a beautiful, premium visual interface
CUSTOM_CSS = """
/* Reset & Styling Variables */
:root {
  --primary-color: #6366f1;
  --primary-hover: #4f46e5;
  --bg-dark-card: #1e293b;
  --border-dark: #334155;
  --text-dark-muted: #94a3b8;
}

.gradio-container {
    font-family: 'Outfit', 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
    max-width: 1280px !important;
    margin: 0 auto !important;
}

/* Modern Gradient Hero Header */
.hero-header {
    background: linear-gradient(135deg, #1e1b4b 0%, #312e81 50%, #4338ca 100%);
    padding: 40px 20px;
    border-radius: 16px;
    margin-bottom: 25px;
    text-align: center;
    border: 1px solid rgba(255, 255, 255, 0.1);
    box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3), 0 8px 10px -6px rgba(0, 0, 0, 0.3);
}

.hero-header h1 {
    font-size: 2.8rem;
    font-weight: 800;
    margin: 0 0 12px 0;
    letter-spacing: -0.03em;
    background: linear-gradient(to right, #a5b4fc, #e9d5ff, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-header p {
    font-size: 1.15rem;
    color: #cbd5e1;
    margin: 0;
    font-weight: 400;
    max-width: 650px;
    margin: 0 auto;
}

/* Modern Segment Cards */
.section-card {
    border-radius: 12px !important;
    border: 1px solid rgba(226, 232, 240, 0.8) !important;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05) !important;
    padding: 20px !important;
    background: #ffffff !important;
}

.dark .section-card {
    border: 1px solid rgba(51, 65, 85, 0.8) !important;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2) !important;
    background: #1e293b !important;
}

/* Styled Match Output Container */
.best-match-wrapper {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.05) 0%, rgba(139, 92, 246, 0.02) 100%);
    border-left: 6px solid #6366f1;
    border-radius: 12px;
    padding: 24px;
    margin-bottom: 20px;
    border-top: 1px solid rgba(99, 102, 241, 0.15);
    border-right: 1px solid rgba(99, 102, 241, 0.15);
    border-bottom: 1px solid rgba(99, 102, 241, 0.15);
    box-shadow: 0 4px 12px rgba(99, 102, 241, 0.05);
}

.dark .best-match-wrapper {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.12) 0%, rgba(139, 92, 246, 0.04) 100%);
    border-top: 1px solid rgba(99, 102, 241, 0.25);
    border-right: 1px solid rgba(99, 102, 241, 0.25);
    border-bottom: 1px solid rgba(99, 102, 241, 0.25);
}

.match-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 12px;
    flex-wrap: wrap;
    gap: 8px;
}

.confidence-pill {
    background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%);
    color: white;
    padding: 6px 14px;
    border-radius: 9999px;
    font-size: 0.85rem;
    font-weight: 700;
    box-shadow: 0 2px 4px rgba(99, 102, 241, 0.3);
}

.match-question {
    font-size: 1.25rem;
    font-weight: 700;
    color: #0f172a;
    margin: 0;
}

.dark .match-question {
    color: #f8fafc;
}

.match-answer {
    font-size: 1.05rem;
    line-height: 1.6;
    color: #334155;
    margin: 12px 0 0 0;
    padding-top: 12px;
    border-top: 1px dashed rgba(99, 102, 241, 0.2);
}

.dark .match-answer {
    color: #cbd5e1;
}

/* Secondary Match Cards */
.alternate-match-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 16px;
    margin-bottom: 12px;
    box-shadow: 0 2px 4px rgba(0, 0, 0, 0.02);
}

.dark .alternate-match-card {
    background: #1e293b;
    border-color: #334155;
}

.alternate-pill {
    background-color: #e2e8f0;
    color: #475569;
    padding: 3px 10px;
    border-radius: 9999px;
    font-size: 0.8rem;
    font-weight: 600;
    display: inline-block;
    margin-bottom: 8px;
}

.dark .alternate-pill {
    background-color: #334155;
    color: #cbd5e1;
}
"""

class FAQAssistant:
    def __init__(self):
        self.data = None
        # Load the sentence-transformers model (downloads on first launch)
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.index = None
        self.question_col = None
        self.answer_col = None
        self.is_indexed = False
        
    def load_csv(self, file_path):
        """Loads CSV with proper encoding fallback."""
        try:
            self.data = pd.read_csv(file_path, encoding='utf-8')
        except UnicodeDecodeError:
            self.data = pd.read_csv(file_path, encoding='latin1')
        self.is_indexed = False
        return self.data

    def build_index(self, question_col, answer_col):
        """Generates embeddings and builds the FAISS index."""
        if self.data is None:
            raise ValueError("No dataset loaded.")
        
        self.question_col = question_col
        self.answer_col = answer_col
        
        # Retrieve non-empty questions
        questions = self.data[self.question_col].astype(str).tolist()
        
        # Generate embeddings
        embeddings = self.model.encode(questions, show_progress_bar=False)
        
        # L2-normalize vectors so inner product equals cosine similarity
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        # Avoid division by zero
        norms[norms == 0] = 1.0
        normalized_embeddings = embeddings / norms
        
        # Convert to float32 (FAISS requirement)
        normalized_embeddings = normalized_embeddings.astype('float32')
        
        # Build FAISS Index for Inner Product (IP)
        dimension = normalized_embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(normalized_embeddings)
        self.is_indexed = True

    def search(self, query_text, k=3):
        """Searches the index and returns closest matches."""
        if not self.is_indexed or self.index is None:
            return []
        
        # Limit k to total rows in dataset
        k = min(k, len(self.data))
        if k <= 0:
            return []
            
        # Encode & normalize query
        query_vector = self.model.encode([query_text])
        query_norm = np.linalg.norm(query_vector, axis=1, keepdims=True)
        if query_norm[0, 0] > 0:
            query_vector = query_vector / query_norm
        query_vector = query_vector.astype('float32')
        
        # Search index
        similarities, indices = self.index.search(query_vector, k)
        
        results = []
        for sim, idx in zip(similarities[0], indices[0]):
            if idx < 0 or idx >= len(self.data):
                continue
            
            # Map cosine similarity to confidence score percentage (0-100)
            confidence = float(sim) * 100
            # Clamp percentage between 0 and 100
            confidence = max(0.0, min(100.0, confidence))
            
            row = self.data.iloc[idx]
            results.append({
                'question': row[self.question_col],
                'answer': row[self.answer_col],
                'score': confidence
            })
        return results

# Initialize Assistant Global instance
assistant = FAQAssistant()

# Gradio Event Handlers
def on_file_upload(file):
    if file is None:
        return gr.update(choices=[]), gr.update(choices=[]), None, "⚠️ Please upload a valid CSV file."
    
    try:
        df = assistant.load_csv(file.name)
        cols = list(df.columns)
        
        # Guess default columns
        q_default = cols[0]
        a_default = cols[1] if len(cols) > 1 else cols[0]
        
        for c in cols:
            c_low = c.lower()
            if 'question' in c_low or 'query' in c_low or 'q' == c_low:
                q_default = c
            elif 'answer' in c_low or 'response' in c_low or 'a' == c_low:
                a_default = c
                
        status = f"📂 Dataset Loaded: **{len(df)}** rows. Please select columns and build index."
        return (
            gr.update(choices=cols, value=q_default, interactive=True),
            gr.update(choices=cols, value=a_default, interactive=True),
            df.head(10),
            status
        )
    except Exception as e:
        return gr.update(choices=[]), gr.update(choices=[]), None, f"❌ Error loading file: {str(e)}"

def on_load_default():
    default_path = "online_customer_faq_expanded.csv"
    if not os.path.exists(default_path):
        return gr.update(choices=[]), gr.update(choices=[]), None, "❌ Default dataset file not found in workspace."
        
    try:
        df = assistant.load_csv(default_path)
        cols = list(df.columns)
        q_default = "question" if "question" in cols else cols[0]
        a_default = "answer" if "answer" in cols else (cols[1] if len(cols) > 1 else cols[0])
        
        # Auto-build index for convenience
        assistant.build_index(q_default, a_default)
        
        status = f"🟢 Loaded & Indexed default dataset (**{len(df)}** entries) automatically using `{q_default}` and `{a_default}` columns."
        return (
            gr.update(choices=cols, value=q_default, interactive=True),
            gr.update(choices=cols, value=a_default, interactive=True),
            df.head(10),
            status
        )
    except Exception as e:
        return gr.update(choices=[]), gr.update(choices=[]), None, f"❌ Error: {str(e)}"

def on_build_index(q_col, a_col):
    if assistant.data is None:
        return "⚠️ Please load a dataset first."
    if not q_col or not a_col:
        return "⚠️ Question and Answer columns must be selected."
        
    try:
        assistant.build_index(q_col, a_col)
        return f"🟢 Index built successfully! **{len(assistant.data)}** entries indexed using `{q_col}` / `{a_col}`."
    except Exception as e:
        return f"❌ Error building index: {str(e)}"

def on_search(query, k):
    if not query:
        return "<div style='color: #ef4444; font-weight: 600; padding: 10px;'>⚠️ Please enter a question to ask the model.</div>"
        
    if not assistant.is_indexed:
        return "<div style='color: #ef4444; font-weight: 600; padding: 10px;'>⚠️ Search index not ready. Please load a dataset and click 'Build Search Index'.</div>"
        
    try:
        results = assistant.search(query, k=int(k))
        if not results:
            return "<div style='color: #f59e0b; font-weight: 600; padding: 10px;'>⚠️ No matches found in dataset.</div>"
            
        html_output = ""
        
        # Best Match
        best = results[0]
        html_output += f"""
        <div class="best-match-wrapper">
            <div class="match-header">
                <span class="confidence-pill">🥇 Best Match — {best['score']:.1f}% Confidence</span>
            </div>
            <p class="match-question">💡 Q: {best['question']}</p>
            <p class="match-answer">✨ A: {best['answer']}</p>
        </div>
        """
        
        # Alternative Matches
        if len(results) > 1:
            html_output += f"""
            <div style="margin-top: 24px;">
                <h3 style="font-size: 1.15rem; font-weight: 700; margin-bottom: 12px;">Alternative Matches</h3>
            """
            for item in results[1:]:
                html_output += f"""
                <div class="alternate-match-card">
                    <span class="alternate-pill">Similarity: {item['score']:.1f}%</span>
                    <p style="font-weight: 700; font-size: 1.05rem; margin: 0 0 6px 0;">Q: {item['question']}</p>
                    <p style="margin: 0; line-height: 1.5; opacity: 0.9;">A: {item['answer']}</p>
                </div>
                """
            html_output += "</div>"
            
        return html_output
    except Exception as e:
        return f"<div style='color: #ef4444; padding: 10px;'>❌ Error during retrieval: {str(e)}</div>"


# Assemble the UI using gr.Blocks
with gr.Blocks() as demo:
    
    # Hero Title Section
    gr.HTML("""
    <div class="hero-header">
        <h1>🔍 Vector-based Product FAQ Assistant</h1>
        <p>Upload a product FAQ CSV dataset, map the fields, and search queries semantically using advanced vector retrieval models.</p>
    </div>
    """)
    
    with gr.Row(equal_height=False):
        
        # Left Panel - Data Source & Index Config
        with gr.Column(scale=2, elem_classes="section-card"):
            gr.Markdown("### 📂 1. Load Knowledge Base")
            
            # Action buttons
            load_default_btn = gr.Button("📂 Load Default Product FAQ", variant="secondary", size="sm")
            
            gr.Markdown("or upload a custom CSV:")
            file_upload = gr.File(label="Upload CSV File", file_types=[".csv"])
            
            status_text = gr.Markdown(
                "⚠️ Status: **No dataset loaded.** Run 'Load Default' or upload a CSV.",
                elem_id="status-container"
            )
            
            gr.Markdown("### ⚙️ 2. Map Columns & Build Index")
            with gr.Row():
                q_dropdown = gr.Dropdown(label="Question Column", choices=[], interactive=False)
                a_dropdown = gr.Dropdown(label="Answer Column", choices=[], interactive=False)
            
            build_index_btn = gr.Button("⚡ Build Search Index", variant="primary")
            
            # Preview Dataset Accordion
            with gr.Accordion("📋 Dataset Preview (Top 10 rows)", open=False):
                df_preview = gr.Dataframe(interactive=False)
                
        # Right Panel - Query & Answer Area
        with gr.Column(scale=3, elem_classes="section-card"):
            gr.Markdown("### 💬 3. Ask Your Question")
            
            user_query = gr.Textbox(
                label="Your Question", 
                placeholder="Type your product inquiry here (e.g., How long does shipping take?)...",
                lines=2
            )
            
            with gr.Row():
                k_slider = gr.Slider(
                    minimum=1, 
                    maximum=5, 
                    value=3, 
                    step=1, 
                    label="Matches to Retrieve (k)"
                )
                search_btn = gr.Button("🎯 Get Answer", variant="primary", scale=2)
                
            gr.Markdown("### 🤖 Answer Output")
            answer_html = gr.HTML(
                "<div style='text-align: center; color: var(--text-dark-muted); padding: 40px 0;'>"
                "Enter a question above and click 'Get Answer' to retrieve matching responses.</div>"
            )

    # Bind Events
    file_upload.change(
        fn=on_file_upload,
        inputs=[file_upload],
        outputs=[q_dropdown, a_dropdown, df_preview, status_text]
    )
    
    load_default_btn.click(
        fn=on_load_default,
        inputs=[],
        outputs=[q_dropdown, a_dropdown, df_preview, status_text]
    )
    
    build_index_btn.click(
        fn=on_build_index,
        inputs=[q_dropdown, a_dropdown],
        outputs=[status_text]
    )
    
    # Enable search on button click or pressing enter in text box
    search_btn.click(
        fn=on_search,
        inputs=[user_query, k_slider],
        outputs=[answer_html]
    )
    user_query.submit(
        fn=on_search,
        inputs=[user_query, k_slider],
        outputs=[answer_html]
    )

if __name__ == "__main__":
    # Run the app locally on port 7860
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        css=CUSTOM_CSS,
        theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="slate")
    )