"""
train_qlora.py — Script principal de Fine-Tuning com QLoRA
Laboratório 07: Especialização de LLMs com LoRA e QLoRA

Passos implementados:
  1. Carregamento do dataset .jsonl
  2. Quantização 4-bit com BitsAndBytesConfig (NF4)
  3. Configuração do LoRA (r=64, alpha=16, dropout=0.1)
  4. Treinamento com SFTTrainer (paged_adamw_32bit, cosine scheduler)
  5. Salvamento do adaptador LoRA
"""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, TaskType, get_peft_model
from trl import SFTTrainer
from datasets import load_dataset

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURAÇÕES — edite aqui conforme necessário
# ─────────────────────────────────────────────────────────────────────────────

# Para usar Llama 2, solicite acesso em: https://huggingface.co/meta-llama/Llama-2-7b-hf
# Alternativa open-source sem restrições:
MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # troque por "meta-llama/Llama-2-7b-hf" se tiver acesso

OUTPUT_DIR = "./llama2-lora-output"
ADAPTER_DIR = "./llama2-lora-adapter"

TRAIN_FILE = "train.jsonl"
TEST_FILE = "test.jsonl"

MAX_SEQ_LENGTH = 1024


# ─────────────────────────────────────────────────────────────────────────────
# PASSO 2 — Configuração da Quantização (QLoRA / BitsAndBytes)
# ─────────────────────────────────────────────────────────────────────────────

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,                        # Quantização em 4-bit
    bnb_4bit_quant_type="nf4",                # NormalFloat-4 (ideal para pesos gaussianos)
    bnb_4bit_compute_dtype=torch.float16,     # Cálculos em float16
    bnb_4bit_use_double_quant=True,           # Double quantization (~0.4 bits/param a menos)
)


# ─────────────────────────────────────────────────────────────────────────────
# PASSO 3 — Arquitetura do LoRA
# ─────────────────────────────────────────────────────────────────────────────

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,    # Tarefa: modelagem causal de linguagem
    r=64,                             # Rank das matrizes de decomposição (obrigatório: 64)
    lora_alpha=16,                    # Fator de escala: ΔW = (alpha/r) * B*A (obrigatório: 16)
    lora_dropout=0.1,                 # Dropout para evitar overfitting (obrigatório: 0.1)
    bias="none",                      # Não treina bias
    target_modules=[                  # Camadas-alvo nas atenções e FFN
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
)


# ─────────────────────────────────────────────────────────────────────────────
# PASSO 4 — TrainingArguments com otimizador e scheduler obrigatórios
# ─────────────────────────────────────────────────────────────────────────────

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,        # Batch efetivo = 4 * 4 = 16
    gradient_checkpointing=True,          # Troca VRAM por recomputação de ativações
    # ── Otimizador obrigatório ──────────────────────────────────────────────
    optim="paged_adamw_32bit",            # AdamW paginado: estados do otimizador vão para CPU
    # ── Learning rate e scheduler obrigatórios ─────────────────────────────
    learning_rate=2e-4,
    lr_scheduler_type="cosine",           # Decaimento suave em curva cosseno
    warmup_ratio=0.03,                    # Primeiros 3% do treino com LR crescente
    # ── Precisão e logging ─────────────────────────────────────────────────
    fp16=True,
    weight_decay=0.001,
    logging_steps=25,
    save_steps=100,
    save_total_limit=2,
    report_to="tensorboard",
    group_by_length=True,                 # Agrupa sequências de tamanho similar (eficiência)
    eval_strategy="steps",
    eval_steps=100,
    load_best_model_at_end=True,
)


# ─────────────────────────────────────────────────────────────────────────────
# FUNÇÕES AUXILIARES
# ─────────────────────────────────────────────────────────────────────────────

def format_prompt(sample: dict) -> str:
    """Formata cada exemplo no template de instrução do Llama 2."""
    return (
        f"<s>[INST] {sample['instruction']} [/INST]\n"
        f"{sample['output']} </s>"
    )


def load_model_and_tokenizer():
    print(f"Carregando modelo: {MODEL_ID}")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",           # Distribui automaticamente entre GPU/CPU
        trust_remote_code=True,
    )
    model.config.use_cache = False   # Desativa KV-cache durante o treino
    model.config.pretraining_tp = 1

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print(f"Modelo carregado. Parâmetros treináveis com LoRA:")
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer


# ─────────────────────────────────────────────────────────────────────────────
# EXECUÇÃO PRINCIPAL
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # Carrega dataset
    print("Carregando dataset...")
    dataset = load_dataset(
        "json",
        data_files={"train": TRAIN_FILE, "test": TEST_FILE},
    )
    print(f"  Treino: {len(dataset['train'])} exemplos")
    print(f"  Teste:  {len(dataset['test'])} exemplos")

    # Carrega modelo e tokenizer
    model, tokenizer = load_model_and_tokenizer()

    # Instancia o SFTTrainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        peft_config=lora_config,
        formatting_func=format_prompt,
        max_seq_length=MAX_SEQ_LENGTH,
        tokenizer=tokenizer,
        args=training_args,
        packing=False,
    )

    # Inicia o treinamento
    print("\nIniciando treinamento...")
    trainer.train()

    # Salva o adaptador LoRA
    print(f"\nSalvando adaptador em: {ADAPTER_DIR}")
    trainer.model.save_pretrained(ADAPTER_DIR)
    tokenizer.save_pretrained(ADAPTER_DIR)

    print("\nTreinamento concluído!")
    print(f"  Adaptador LoRA salvo em: {ADAPTER_DIR}")


if __name__ == "__main__":
    main()
