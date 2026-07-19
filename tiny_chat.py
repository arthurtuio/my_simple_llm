import random
from typing import Optional

import torch
from torch import nn


# ============================================================
# 1. CONFIGURAÇÕES
# ============================================================

random.seed(42)
torch.manual_seed(42)

# Para este modelo pequeno, CPU é suficiente.
DEVICE = torch.device("cpu")

# Tokens especiais.
USER_TOKEN = "¤"
ASSISTANT_TOKEN = "¶"
END_TOKEN = "¬"
PAD_TOKEN = "¦"
UNKNOWN_TOKEN = "�"


# ============================================================
# 2. DADOS DE TREINAMENTO
# ============================================================

# Cada item possui:
# (mensagem do usuário, resposta esperada)

conversation_pairs = [
    ("bom dia", "bom dia"),
    ("boa tarde", "boa tarde"),
    ("boa noite", "boa noite"),
    ("oi", "olá"),
    ("olá", "oi"),
    ("tudo bem?", "tudo bem, e com você?"),
    ("qual é o seu nome?", "meu nome é tiny"),
    ("como você está?", "estou bem"),
    ("obrigado", "de nada"),
    ("tchau", "tchau"),
]


def normalize_text(text: str) -> str:
    """
    Coloca o texto em minúsculas e remove espaços duplicados.
    """
    return " ".join(text.lower().strip().split())


def create_training_sequence(user_text: str, assistant_text: str) -> str:
    """
    Transforma a conversa em uma única sequência.

    Exemplo:
    ¤bom dia¶bom dia¬
    """
    user_text = normalize_text(user_text)
    assistant_text = normalize_text(assistant_text)

    return (
        USER_TOKEN
        + user_text
        + ASSISTANT_TOKEN
        + assistant_text
        + END_TOKEN
    )


training_sequences = [
    create_training_sequence(user, assistant)
    for user, assistant in conversation_pairs
]


# ============================================================
# 3. TOKENIZADOR
# ============================================================

# Neste projeto, cada caractere é um token.
#
# Modelos modernos normalmente trabalham com pedaços de palavras,
# mas caracteres deixam o funcionamento mais fácil de entender.

all_text = "".join(training_sequences)

characters = sorted(
    set(
        all_text
        + PAD_TOKEN
        + UNKNOWN_TOKEN
    )
)

vocabulary_size = len(characters)

# Caractere -> número
char_to_id = {
    character: index
    for index, character in enumerate(characters)
}

# Número -> caractere
id_to_char = {
    index: character
    for character, index in char_to_id.items()
}

PAD_ID = char_to_id[PAD_TOKEN]
UNKNOWN_ID = char_to_id[UNKNOWN_TOKEN]


def encode(text: str) -> list[int]:
    """
    Converte texto em números.

    Exemplo:
    'bom' -> [4, 15, 13]
    """
    return [
        char_to_id.get(character, UNKNOWN_ID)
        for character in text
    ]


def decode(token_ids: list[int]) -> str:
    """
    Converte números novamente em texto.
    """
    return "".join(
        id_to_char[token_id]
        for token_id in token_ids
    )


print("Vocabulário:")
print(characters)
print()

print("Tamanho do vocabulário:", vocabulary_size)
print()


# ============================================================
# 4. PREPARAÇÃO DOS DADOS
# ============================================================

encoded_sequences = [
    encode(sequence)
    for sequence in training_sequences
]

# A entrada não contém o último token.
# O alvo não contém o primeiro token.
#
# Sequência:
# ¤bom dia¶bom dia¬
#
# Entrada:
# ¤bom dia¶bom dia
#
# Alvo:
# bom dia¶bom dia¬

maximum_steps = max(
    len(sequence) - 1
    for sequence in encoded_sequences
)

input_rows = []
target_rows = []

for sequence in encoded_sequences:
    input_sequence = sequence[:-1]
    target_sequence = sequence[1:]

    input_padding_size = maximum_steps - len(input_sequence)
    target_padding_size = maximum_steps - len(target_sequence)

    padded_input = (
        input_sequence
        + [PAD_ID] * input_padding_size
    )

    padded_target = (
        target_sequence
        + [PAD_ID] * target_padding_size
    )

    input_rows.append(padded_input)
    target_rows.append(padded_target)


inputs = torch.tensor(
    input_rows,
    dtype=torch.long,
    device=DEVICE,
)

targets = torch.tensor(
    target_rows,
    dtype=torch.long,
    device=DEVICE,
)


# ============================================================
# 5. MODELO DE LINGUAGEM
# ============================================================

class TinyRNNLanguageModel(nn.Module):
    """
    Uma rede neural recorrente implementada manualmente.

    Não usamos:
    - nn.RNN
    - nn.GRU
    - nn.LSTM
    - Transformer
    - modelos pré-treinados

    A rede possui:

    1. Uma tabela de embeddings.
    2. Uma memória, chamada estado oculto.
    3. Uma camada de saída que prevê o próximo caractere.
    """

    def __init__(
        self,
        vocabulary_size: int,
        embedding_dimension: int = 32,
        hidden_dimension: int = 64,
    ):
        super().__init__()

        self.vocabulary_size = vocabulary_size
        self.embedding_dimension = embedding_dimension
        self.hidden_dimension = hidden_dimension

        # Cada caractere recebe inicialmente um vetor aleatório.
        self.embedding = nn.Parameter(
            torch.randn(
                vocabulary_size,
                embedding_dimension,
            ) * 0.05
        )

        # Pesos que transformam o embedding no estado oculto.
        self.weight_input_hidden = nn.Parameter(
            torch.empty(
                embedding_dimension,
                hidden_dimension,
            )
        )

        # Pesos que carregam informações do estado anterior.
        self.weight_hidden_hidden = nn.Parameter(
            torch.empty(
                hidden_dimension,
                hidden_dimension,
            )
        )

        self.hidden_bias = nn.Parameter(
            torch.zeros(hidden_dimension)
        )

        # Pesos que transformam o estado oculto
        # nas probabilidades dos caracteres.
        self.weight_hidden_output = nn.Parameter(
            torch.empty(
                hidden_dimension,
                vocabulary_size,
            )
        )

        self.output_bias = nn.Parameter(
            torch.zeros(vocabulary_size)
        )

        # Inicialização aleatória dos pesos.
        nn.init.xavier_uniform_(
            self.weight_input_hidden
        )

        nn.init.orthogonal_(
            self.weight_hidden_hidden
        )

        nn.init.xavier_uniform_(
            self.weight_hidden_output
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        batch_size, sequence_length = input_ids.shape

        if hidden is None:
            hidden = torch.zeros(
                batch_size,
                self.hidden_dimension,
                device=input_ids.device,
            )

        all_logits = []

        for position in range(sequence_length):
            token_ids = input_ids[:, position]

            # Busca o embedding correspondente a cada caractere.
            current_embedding = self.embedding[token_ids]

            # Fórmula da RNN:
            #
            # h_t = tanh(
            #     x_t @ W_xh
            #     + h_anterior @ W_hh
            #     + bias
            # )

            hidden = torch.tanh(
                current_embedding
                @ self.weight_input_hidden

                + hidden
                @ self.weight_hidden_hidden

                + self.hidden_bias
            )

            # Transforma o estado oculto em uma pontuação
            # para cada caractere possível.
            logits = (
                hidden
                @ self.weight_hidden_output
                + self.output_bias
            )

            all_logits.append(logits)

        stacked_logits = torch.stack(
            all_logits,
            dim=1,
        )

        return stacked_logits, hidden


model = TinyRNNLanguageModel(
    vocabulary_size=vocabulary_size,
    embedding_dimension=32,
    hidden_dimension=64,
).to(DEVICE)


number_of_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

print("Quantidade de parâmetros:", number_of_parameters)
print()


# ============================================================
# 6. FUNÇÃO DE ERRO E OTIMIZADOR
# ============================================================

# A CrossEntropyLoss compara a resposta correta com
# as pontuações produzidas pelo modelo.
#
# ignore_index faz com que o padding não conte no erro.

loss_function = nn.CrossEntropyLoss(
    ignore_index=PAD_ID
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01,
)


# ============================================================
# 7. TREINAMENTO
# ============================================================

maximum_epochs = 3000

model.train()

for epoch in range(maximum_epochs):
    # Remove os gradientes calculados anteriormente.
    optimizer.zero_grad()

    # O modelo tenta prever todos os próximos caracteres.
    logits, _ = model(inputs)

    # Ajustamos o formato para:
    #
    # logits:
    # [quantidade de tokens, tamanho do vocabulário]
    #
    # targets:
    # [quantidade de tokens]

    loss = loss_function(
        logits.reshape(-1, vocabulary_size),
        targets.reshape(-1),
    )

    # Backpropagation:
    # calcula como cada peso contribuiu para o erro.
    loss.backward()

    # Evita que os gradientes de uma RNN cresçam demais.
    nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0,
    )

    # Atualiza os pesos.
    optimizer.step()

    if epoch % 100 == 0:
        print(
            f"Época {epoch:4d} | "
            f"Erro: {loss.item():.6f}"
        )

    # Para antes do limite caso o modelo já tenha
    # praticamente memorizado os exemplos.
    if loss.item() < 0.02:
        print()
        print(
            f"Treinamento encerrado na época {epoch}."
        )
        print(
            f"Erro final: {loss.item():.6f}"
        )
        break


# ============================================================
# 8. GERAÇÃO DE RESPOSTA
# ============================================================

def generate_response(
    user_message: str,
    maximum_new_characters: int = 100,
) -> str:

    model.eval()

    normalized_message = normalize_text(
        user_message
    )

    # Exemplo:
    # ¤bom dia¶
    prompt = (
        USER_TOKEN
        + normalized_message
        + ASSISTANT_TOKEN
    )

    prompt_ids = torch.tensor(
        [encode(prompt)],
        dtype=torch.long,
        device=DEVICE,
    )

    generated_characters = []

    with torch.no_grad():
        # Processa toda a mensagem do usuário.
        logits, hidden = model(prompt_ids)

        for _ in range(maximum_new_characters):
            # Seleciona o caractere com maior pontuação.
            next_token_id = int(
                torch.argmax(
                    logits[0, -1]
                ).item()
            )

            next_character = id_to_char[
                next_token_id
            ]

            # O token de fim indica que a resposta acabou.
            if next_character == END_TOKEN:
                break

            # Não exibimos tokens internos.
            if next_character not in {
                USER_TOKEN,
                ASSISTANT_TOKEN,
                PAD_TOKEN,
            }:
                generated_characters.append(
                    next_character
                )

            # O caractere gerado volta para o modelo
            # como entrada do próximo passo.
            next_input = torch.tensor(
                [[next_token_id]],
                dtype=torch.long,
                device=DEVICE,
            )

            logits, hidden = model(
                next_input,
                hidden,
            )

    return "".join(generated_characters)


# ============================================================
# 9. TESTES
# ============================================================

print()
print("Testes após o treinamento:")
print()

test_messages = [
    "bom dia",
    "boa tarde",
    "oi",
    "tudo bem?",
    "qual é o seu nome?",
    "obrigado",
    "tchau",
]

for message in test_messages:
    response = generate_response(message)

    print(f"Você: {message}")
    print(f"Modelo: {response}")
    print()


# ============================================================
# 10. CHAT INTERATIVO
# ============================================================

print("Digite 'sair' para encerrar.")
print()

while True:
    user_message = input("Você: ")

    if normalize_text(user_message) == "sair":
        break

    response = generate_response(user_message)

    print("Modelo:", response)
    print()


# ============================================================
# 11. SALVAR O MODELO
# ============================================================

torch.save(
    {
        "model_state": model.state_dict(),
        "characters": characters,
        "conversation_pairs": conversation_pairs,
        "embedding_dimension": 32,
        "hidden_dimension": 64,
    },
    "tiny_chat_model.pt",
)

print("Modelo salvo em tiny_chat_model.pt")