import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

#---------------------------------------
# Load Base Model
#---------------------------------------

model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

base_model = AutoModelForCausalLM.from_pretrained(
    model_name
)

#---------------------------------------
# Load Tokenizer
#---------------------------------------

tokenizer = AutoTokenizer.from_pretrained(
    "tinyllama_adapter"
)

tokenizer.pad_token = tokenizer.eos_token

#---------------------------------------
# Load Fine Tuned Adapter
#---------------------------------------

model = PeftModel.from_pretrained(
    base_model,
    "tinyllama_adapter"
)

#---------------------------------------
# Device Configuration
#---------------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

model.to(device)

model.eval()


#---------------------------------------
# Insurance Assistant Function
#---------------------------------------

def insurance_assistant(question):

    prompt = f"""
### Question:
{question}

### Answer:
"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    )

    inputs = {
        k:v.to(device)
        for k,v in inputs.items()
    }

    with torch.no_grad():

        output = model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0.7,
            do_sample=True
        )


    response = tokenizer.decode(
        output[0],
        skip_special_tokens=True
    )

    # Display only generated answer
    if "### Answer:" in response:
        response = response.split("### Answer:")[-1].strip()

    return response


#---------------------------------------
# Gradio Interface
#---------------------------------------

demo = gr.Interface(

    fn=insurance_assistant,

    inputs=gr.Textbox(
        lines=2,
        placeholder="Ask your insurance related question here...",
        label="Insurance Question"
    ),

    outputs=gr.Textbox(
        label="Insurance Assistant Response"
    ),

    title="Insurance Services Assistant",

    description="""
Ask questions related to:
• Health Insurance
• Life Insurance
• Motor Insurance
• Claims
• Premium Payments
• Policy Renewal
• Travel Insurance
and much more.
"""
)


#---------------------------------------
# Launch Application
#---------------------------------------

demo.launch()
