"""
inference.py — Testa o modelo fine-tunado com o adaptador LoRA
Laboratório 07: Especialização de LLMs com LoRA e QLoRA
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

MODEL_ID    = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # mesmo modelo base do treino
ADAPTER_DIR = "./llama2-lora-adapter"

# Quantização 4-bit para inferência eficiente
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

print("Carregando modelo base...")
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)

print("Carregando adaptador LoRA...")
model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
model.eval()

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

def ask(question: str, max_new_tokens: int = 300) -> str:
    prompt = f"<s>[INST] {question} [/INST]\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            eos_token_id=tokenizer.eos_token_id,
        )
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response.split("[/INST]")[-1].strip()


if __name__ == "__main__":
    questions = [
        "O que é LoRA e como ele reduz o número de parâmetros treináveis?",
        "Qual a diferença entre QLoRA e fine-tuning tradicional?",
        "Por que usar o otimizador paged_adamw_32bit no treinamento de LLMs?",
    ]

    for q in questions:
        print(f"\n{'='*60}")
        print(f"Pergunta: {q}")
        print(f"Resposta: {ask(q)}")
