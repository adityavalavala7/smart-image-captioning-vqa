import gradio as gr
from PIL import Image
from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration,
    BlipForQuestionAnswering
)

# Load models
processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

caption_model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

vqa_model = BlipForQuestionAnswering.from_pretrained(
    "Salesforce/blip-vqa-base"
)

def process(image, question):
    # Generate Caption
    caption_inputs = processor(image, return_tensors="pt")
    caption_output = caption_model.generate(**caption_inputs)

    caption = processor.decode(
        caption_output[0],
        skip_special_tokens=True
    )

    # Answer Question
    answer = ""

    if question.strip():
        vqa_inputs = processor(
            image,
            question,
            return_tensors="pt"
        )

        vqa_output = vqa_model.generate(**vqa_inputs)

        answer = processor.decode(
            vqa_output[0],
            skip_special_tokens=True
        )

    return caption, answer

demo = gr.Interface(
    fn=process,
    inputs=[
        gr.Image(type="pil", label="Upload Image"),
        gr.Textbox(
            label="Ask a Question",
            placeholder="What is in the image?"
        )
    ],
    outputs=[
        gr.Textbox(label="Generated Caption"),
        gr.Textbox(label="Answer")
    ],
    title="Smart Image Captioning & Visual Question Answering",
    description="Upload an image and ask questions about it."
)

demo.launch(share=True)
