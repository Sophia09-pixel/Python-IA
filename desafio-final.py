import json

from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:1235/v1",
    api_key="lm-studio-api-key",
)

MODELO = "nvidia/nemotron-3-nano-4b"


def carregar_resenhas(caminho):
    """Etapa 1: cada linha do arquivo vira um item da lista."""
    with open(caminho, encoding="utf-8") as arquivo:
        return [linha.strip() for linha in arquivo if linha.strip()]


def interpretar_resposta(texto):
    """Extrai o JSON mesmo se o modelo escrever texto em volta."""
    texto = texto.strip()
    inicio = texto.find("{")
    fim = texto.rfind("}")
    if inicio == -1 or fim == -1:
        raise ValueError(f"A resposta não contém JSON: {texto}")
    return json.loads(texto[inicio : fim + 1])


def consultar_modelo(linha):
    """Etapa 2: envia uma resenha e pede usuario, original, tradução e avaliação."""
    resposta = client.chat.completions.create(
        model=MODELO,
        messages=[
            {
                "role": "system",
                "content": (
                    "Você analisa resenhas de aplicativos. "
                    "Responda apenas com um JSON válido, sem texto extra."
                ),
            },
            {
                "role": "user",
                "content": (
                    "A linha está no formato id$usuario$resenha.\n"
                    "Devolva um JSON com estas chaves:\n"
                    '- "usuario": nome do usuário\n'
                    '- "resenha_original": texto original da resenha\n'
                    '- "traducao": tradução da resenha para o português\n'
                    '- "avaliacao": exatamente "positiva", "negativa" ou "neutra"\n\n'
                    f"Linha:\n{linha}"
                ),
            },
        ],
        temperature=0.2,
    )
    dados = interpretar_resposta(resposta.choices[0].message.content)
    avaliacao = str(dados.get("avaliacao", "")).strip().lower()
    equivalentes = {
        "positive": "positiva",
        "negative": "negativa",
        "neutral": "neutra",
        "positivo": "positiva",
        "negativo": "negativa",
        "neutro": "neutra",
    }
    dados["avaliacao"] = equivalentes.get(avaliacao, avaliacao)
    return dados


def resumir_resenhas(resenhas, separador="\n---\n"):
    """Etapa 4: conta as avaliações e junta os itens em uma única string."""
    contagem = {"positiva": 0, "negativa": 0, "neutra": 0}
    partes = []

    for item in resenhas:
        avaliacao = str(item.get("avaliacao", "")).strip().lower()
        if avaliacao in contagem:
            contagem[avaliacao] += 1

        partes.append(
            "\n".join(
                [
                    f"Usuário: {item.get('usuario', '')}",
                    f"Original: {item.get('resenha_original', '')}",
                    f"Tradução: {item.get('traducao', '')}",
                    f"Avaliação: {avaliacao}",
                ]
            )
        )

    texto = separador.join(partes)
    return contagem, texto


def main():
    linhas = carregar_resenhas("resenhas-app-gpt.txt")

    # Etapa 3: cada resposta do modelo vira um dicionário na lista.
    resenhas = []
    for indice, linha in enumerate(linhas, start=1):
        print(f"Processando {indice}/{len(linhas)}...")
        resenhas.append(consultar_modelo(linha))

    contagem, texto = resumir_resenhas(resenhas)
    print("\nContagem:", contagem)
    print("\nResenhas unidas:\n")
    print(texto)


if __name__ == "__main__":
    main()
