"""
Passo 1 — Geração de Dataset Sintético via OpenAI API
Laboratório 07: Especialização de LLMs com LoRA e QLoRA
"""

import openai
import json
import random
import pathlib

# ── Configure sua chave aqui ──────────────────────────────────────────────────
OPENAI_API_KEY = "SUA_CHAVE_AQUI"

DOMAIN_SYSTEM = (
    "Você é um especialista em Machine Learning, Deep Learning e LLMs. "
    "Responda de forma clara, técnica e em português brasileiro."
)

TOPICS = [
    "fine-tuning de LLMs",
    "LoRA (Low-Rank Adaptation)",
    "QLoRA e quantização de modelos",
    "PEFT com Hugging Face",
    "SFTTrainer e biblioteca TRL",
    "bitsandbytes e quantização 4-bit",
    "avaliação de modelos de linguagem",
    "engenharia de prompts",
    "geração de datasets sintéticos",
    "otimizadores para LLMs (AdamW, paged_adamw)",
    "transfer learning em NLP",
    "tokenização e vocabulário de LLMs",
    "overfitting e regularização em LLMs",
    "gradient checkpointing",
    "mixed precision training (fp16/bf16)",
]


def generate_pair(client: openai.OpenAI, topic: str) -> dict:
    prompt = (
        f'Gere UMA pergunta técnica sobre o tema "{topic}" e sua resposta detalhada. '
        'Retorne SOMENTE um JSON válido, sem markdown, no formato: '
        '{"instruction": "pergunta aqui", "output": "resposta detalhada aqui"}'
    )
    resp = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": DOMAIN_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=0.85,
        max_tokens=600,
    )
    raw = resp.choices[0].message.content.strip()
    return json.loads(raw)


def save_jsonl(data: list, path: str):
    pathlib.Path(path).write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in data),
        encoding="utf-8",
    )
    print(f"  Salvo: {path} ({len(data)} registros)")


def main():
    client = openai.OpenAI(api_key=OPENAI_API_KEY)

    print("Gerando dataset sintético...")
    pairs = []
    for i in range(55):  # gera 55 para garantir mínimo de 50 válidos
        topic = TOPICS[i % len(TOPICS)]
        try:
            pair = generate_pair(client, topic)
            pairs.append(pair)
            print(f"  [{i+1}/55] OK — {topic}")
        except Exception as e:
            print(f"  [{i+1}/55] ERRO — {topic}: {e}")

    if len(pairs) < 50:
        print(f"AVISO: apenas {len(pairs)} pares gerados (mínimo recomendado: 50)")

    random.shuffle(pairs)
    split = int(len(pairs) * 0.9)
    train_data = pairs[:split]
    test_data = pairs[split:]

    print("\nSalvando arquivos...")
    save_jsonl(train_data, "train.jsonl")
    save_jsonl(test_data, "test.jsonl")

    print(f"\nConcluído! Treino: {len(train_data)} | Teste: {len(test_data)}")


if __name__ == "__main__":
    main()
