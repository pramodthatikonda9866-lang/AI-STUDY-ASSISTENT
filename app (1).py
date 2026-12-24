
import gradio as gr
from google import genai
from google.genai import types
from google.colab import userdata
import os

# 1. Initialize Gemini Client securely
try:
    api_key = os.getenv('GEMINI')
    client = genai.Client(api_key=api_key)
except Exception as e:
    print(f"Warning: Could not load API key from secrets: {e}")
    print("Please ensure you have set 'GEMINI' in your Colab Secrets (the key icon on the left).")

# 2. Define our 3 distinct assistant personalities
PERSONALITIES = {
    "friendly": (
        "You are a friendly, casual, and warm Study Assistant. Use an encouraging, "
        "informal tone, include helpful analogies, and use emojis to make learning fun and approachable!"
    ),
    "academic": (
        "You are a highly professional, academic, and rigorous Study Assistant. "
        "Use a formal, objective tone, with precise academic terminology, structured logic, "
        "and comprehensive explanations without informal language or emojis."
    ),
    "creative": (
        "You are an imaginative, whimsical, and artistic Study Assistant. "
        "Explain concepts using engaging stories, rich metaphors, science-fiction scenarios, "
        "or theatrical setups to make learning a memorable literary adventure!"
    )
}

# 3. Main helper function to query Gemini
def ask_gemini(prompt: str, personality: str = 'friendly', model_name: str = 'gemini-3.5-flash-lite') -> str:
    """
    Queries the Gemini API with a selected system prompt to shape the response style.
    """
    system_instruction = PERSONALITIES.get(personality, PERSONALITIES["friendly"])

    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=1.3,
        max_output_tokens=1024
    )

    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=config
        )
        return response.text
    except Exception as e:
        return f"An error occurred: {e}"

# 4. Build and customize the Gradio Interface
with gr.Blocks() as demo:

    # Header section with clean alignment
    gr.Markdown(
        """
        <div style="text-align: center; padding: 20px 0;">
            <h1 style="font-size: 2.5rem; font-weight: 800; color: #4F46E5; margin-bottom: 8px;">
                🎓 PRAMOD'S AI POWERED ASSISTANT
            </h1>
            <p style="font-size: 1.1rem; color: #4B5563;">
                Get your queries resolved instantly by choosing your preferred study guide persona.
            </p>
        </div>
        """
    )

    # Main workspace layout
    with gr.Row():
        # Left Column: Input controls
        with gr.Column(scale=1):
            gr.Markdown("### 🛠️ Configuration & Query")

            question_input = gr.Textbox(
                lines=5,
                placeholder="Ask me anything you'd like to study or understand...",
                label="Your Question",
                elem_id="question-box"
            )

            personality_input = gr.Radio(
                choices=list(PERSONALITIES.keys()),
                value="friendly",
                label="Assistant Personality"
            )

            submit_btn = gr.Button("🚀 Submit Question", variant="primary")

        # Right Column: Output area
        with gr.Column(scale=2):
            gr.Markdown("### 📝 Generated Response")

            answer_output = gr.Textbox(
                lines=15,
                label="Response Area",
                interactive=False
            )

    # Set up event handling
    submit_btn.click(
        fn=ask_gemini,
        inputs=[question_input, personality_input],
        outputs=answer_output
    )

# 5. Launch the app
# In Colab/Notebooks, this will automatically generate a public shareable link
demo.launch(theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="slate") ,servername="0.0.0.0",server_port=int(os.environ.get("PORT",7860)))
