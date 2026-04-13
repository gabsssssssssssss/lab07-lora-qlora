# Laboratório 07 — Especialização de LLMs com LoRA e QLoRA

Fine-tuning eficiente de um modelo de linguagem fundacional usando **PEFT/LoRA** e **QLoRA** para viabilizar o treinamento em hardware limitado.

---

## Estrutura do Projeto

```
lab07-lora-qlora/
├── generate_dataset.py   # Passo 1: Gera dataset sintético via OpenAI API
├── train_qlora.py        # Passos 2-4: Quantização + LoRA + Treinamento
├── inference.py          # Testa o modelo fine-tunado
├── requirements.txt      # Dependências
├── train.jsonl           # Dataset de treino (gerado)
└── test.jsonl            # Dataset de teste (gerado)
```

---

## Configurações Obrigatórias Implementadas

| Parâmetro | Valor | Local |
|-----------|-------|-------|
| Rank (r) | 64 | `LoraConfig` |
| Alpha (α) | 16 | `LoraConfig` |
| Dropout | 0.1 | `LoraConfig` |
| Quantização | 4-bit NF4 | `BitsAndBytesConfig` |
| Otimizador | `paged_adamw_32bit` | `TrainingArguments` |
| Scheduler | `cosine` | `TrainingArguments` |
| Warmup Ratio | 0.03 | `TrainingArguments` |

---

## Como Executar

### 1. Instalar dependências

```bash
pip install -r requirements.txt
```

### 2. Gerar o dataset sintético

Edite `generate_dataset.py` e insira sua chave da OpenAI:

```python
OPENAI_API_KEY = "sua-chave-aqui"
```

Execute:

```bash
python generate_dataset.py
```

Isso gera `train.jsonl` (≥45 exemplos) e `test.jsonl` (≥5 exemplos).

### 3. Rodar o treinamento

```bash
python train_qlora.py
```

O adaptador LoRA será salvo em `./llama2-lora-adapter`.

### 4. Testar inferência

```bash
python inference.py
```

---

## Modelo Base

Por padrão, o projeto usa `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (open-source, sem restrições).

Para usar **Llama 2 7B**, solicite acesso em [huggingface.co/meta-llama](https://huggingface.co/meta-llama/Llama-2-7b-hf) e troque em `train_qlora.py`:

```python
MODEL_ID = "meta-llama/Llama-2-7b-hf"
```

---

## Requisitos de Hardware

| Modelo | VRAM mínima |
|--------|-------------|
| TinyLlama 1.1B (padrão) | ~4 GB |
| Llama 2 7B | ~6 GB |

Compatível com Google Colab (GPU gratuita).

---

## Release

Versão atual: **v1.0**
