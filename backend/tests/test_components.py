"""
test_components.py - Testes Unitários dos Componentes Fundamentais do Transformer (Etapa 5.3)

Valida isoladamente e em fluxo integrado:
- TokenEmbedding
- PositionalEmbedding
- MultiHeadAttention (incluindo máscara causal rigorosa)
- FeedForward
- Propagação de gradientes (forward + backward sem NaN/Inf)
- Compatibilidade em CPU e CUDA
"""

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.model.attention import MultiHeadAttention
from backend.model.embeddings import PositionalEmbedding, TokenEmbedding
from backend.model.feedforward import FeedForward

# Configurações padrão do projeto
VOCAB_SIZE = 64
BLOCK_SIZE = 64
N_EMBD = 128
N_HEAD = 4
HEAD_SIZE = 32
DROPOUT = 0.1


def get_devices():
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    return devices


def test_embeddings(device: torch.device):
    tok_emb = TokenEmbedding(vocab_size=VOCAB_SIZE, n_embd=N_EMBD).to(device)
    pos_emb = PositionalEmbedding(block_size=BLOCK_SIZE, n_embd=N_EMBD).to(device)

    # 1. Formatos, dimensões e diferentes comprimentos de sequência
    for B, T in [(4, 1), (8, 16), (32, BLOCK_SIZE)]:
        idx = torch.randint(0, VOCAB_SIZE, (B, T), dtype=torch.long, device=device)
        t_out = tok_emb(idx)
        p_out = pos_emb(T, device=device)

        assert t_out.shape == (B, T, N_EMBD), f"Shape TokenEmbedding incorreto: {t_out.shape}"
        assert p_out.shape == (T, N_EMBD), f"Shape PositionalEmbedding incorreto: {p_out.shape}"
        assert (
            t_out.device.type == device.type and p_out.device.type == device.type
        ), "Dispositivo não preservado."

        # Compatibilidade de soma (B, T, C) + (T, C) -> (B, T, C)
        combined = t_out + p_out
        assert combined.shape == (B, T, N_EMBD), "Soma de embeddings falhou."
        assert torch.isfinite(combined).all(), "NaN/Inf detectado nos embeddings."

    # 2. Entradas inválidas
    try:
        tok_emb(torch.tensor([[-1, 0]], dtype=torch.long, device=device))
        raise AssertionError("Deveria rejeitar índice negativo.")
    except ValueError:
        pass

    try:
        tok_emb(torch.tensor([[0, VOCAB_SIZE]], dtype=torch.long, device=device))
        raise AssertionError("Deveria rejeitar índice >= vocab_size.")
    except ValueError:
        pass

    try:
        pos_emb(BLOCK_SIZE + 1, device=device)
        raise AssertionError("Deveria rejeitar sequência > block_size.")
    except ValueError:
        pass


def test_attention(device: torch.device):
    attn = MultiHeadAttention(
        n_embd=N_EMBD,
        n_head=N_HEAD,
        block_size=BLOCK_SIZE,
        dropout=DROPOUT,
    ).to(device)
    assert attn.head_size == HEAD_SIZE, f"head_size esperado {HEAD_SIZE}, obtido {attn.head_size}"

    B, T = 4, 32
    x = torch.randn(B, T, N_EMBD, device=device)

    # 1. Shape em modo eval e train (dropout)
    attn.eval()
    out_eval_1 = attn(x)
    out_eval_2 = attn(x)
    assert out_eval_1.shape == (B, T, N_EMBD), f"Shape de saída incorreto: {out_eval_1.shape}"
    assert out_eval_1.device.type == device.type
    assert torch.allclose(out_eval_1, out_eval_2), "Em eval(), a saída deve ser determinística."
    assert torch.isfinite(out_eval_1).all(), "NaN/Inf detectado na atenção."

    attn.train()
    torch.manual_seed(123)
    out_train_1 = attn(x)
    torch.manual_seed(456)
    out_train_2 = attn(x)
    assert not torch.allclose(out_train_1, out_train_2), "Dropout em modo train() não alterou as saídas."

    # 2. Teste rigoroso de causalidade: alterar tokens futuros não altera posições anteriores
    attn.eval()
    x_orig = torch.randn(2, 16, N_EMBD, device=device)
    x_modified = x_orig.clone()
    # Altera fortemente todas as posições futuras a partir do índice 6
    x_modified[:, 6:, :] = x_modified[:, 6:, :] + 50.0

    with torch.no_grad():
        y_orig = attn(x_orig)
        y_mod = attn(x_modified)

    # Posições 0..5 devem ser idênticas (nenhum acesso ao futuro)
    assert torch.allclose(y_orig[:, :6, :], y_mod[:, :6, :], atol=1e-6), (
        "Vazamento de informação futura detectado na máscara causal!"
    )
    # Posições >= 6 devem mudar
    assert not torch.allclose(y_orig[:, 6:, :], y_mod[:, 6:, :]), (
        "Posições modificadas deveriam produzir saídas diferentes."
    )


def test_feedforward(device: torch.device):
    ffn = FeedForward(n_embd=N_EMBD, dropout=DROPOUT).to(device)
    ffn.eval()

    for B, T in [(2, 1), (8, 24), (16, BLOCK_SIZE)]:
        x = torch.randn(B, T, N_EMBD, device=device)
        out = ffn(x)
        assert out.shape == (B, T, N_EMBD), f"Shape FeedForward incorreto: {out.shape}"
        assert out.device.type == device.type
        assert torch.isfinite(out).all(), "NaN/Inf detectado no FeedForward."
        assert not torch.allclose(out, x), "FeedForward não transformou a entrada."


def test_gradients(device: torch.device):
    tok_emb = TokenEmbedding(vocab_size=VOCAB_SIZE, n_embd=N_EMBD).to(device)
    pos_emb = PositionalEmbedding(block_size=BLOCK_SIZE, n_embd=N_EMBD).to(device)
    attn = MultiHeadAttention(
        n_embd=N_EMBD, n_head=N_HEAD, block_size=BLOCK_SIZE, dropout=DROPOUT
    ).to(device)
    ffn = FeedForward(n_embd=N_EMBD, dropout=DROPOUT).to(device)

    for m in (tok_emb, pos_emb, attn, ffn):
        m.train()
        m.zero_grad()

    idx = torch.randint(0, VOCAB_SIZE, (8, 32), dtype=torch.long, device=device)
    x = tok_emb(idx) + pos_emb(idx)
    x = attn(x)
    out = ffn(x)

    loss = out.pow(2).mean()
    loss.backward()

    for name, module in [
        ("TokenEmbedding", tok_emb),
        ("PositionalEmbedding", pos_emb),
        ("MultiHeadAttention", attn),
        ("FeedForward", ffn),
    ]:
        for p_name, param in module.named_parameters():
            assert param.grad is not None, f"Gradiente ausente em {name}.{p_name}"
            assert torch.isfinite(param.grad).all(), f"Gradiente NaN/Inf em {name}.{p_name}"
            assert param.grad.abs().sum().item() > 0.0, f"Gradiente zerado em {name}.{p_name}"


def run_all_tests():
    devices = get_devices()
    print("=" * 70)
    print("   QUESTFORGE - ETAPA 5.3: TESTES DOS COMPONENTES DO TRANSFORMER")
    print("=" * 70)

    total_passed = 0
    for dev in devices:
        dev_label = f"{dev.type.upper()}" + (
            f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""
        )
        print(f"\n--- Executando testes em: {dev_label} ---")

        test_embeddings(dev)
        print("  [OK] Embeddings (shapes, soma, comprimentos variados, entradas inválidas)")
        total_passed += 1

        test_attention(dev)
        print("  [OK] MultiHeadAttention (4 cabeças, dropout, causalidade estrita)")
        total_passed += 1

        test_feedforward(dev)
        print("  [OK] FeedForward (expansão 4x, GELU, comprimentos variados)")
        total_passed += 1

        test_gradients(dev)
        print("  [OK] Propagação de gradientes (forward + backward sem NaN/Inf)")
        total_passed += 1

    print("\n" + "=" * 70)
    print(f" TODOS OS {total_passed} BLOCOS DE TESTES PASSARAM COM SUCESSO!")
    print("=" * 70)


if __name__ == "__main__":
    run_all_tests()
