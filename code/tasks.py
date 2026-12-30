"""Tarefas formais com ground-truth computável (ou ausente, no caso L_T=3).

Mapping tarefa → classe Chomsky:
- abn         (L_T = 0, Regular):     prefixo (ab)^n   → continuação (ab)^n
- anbn        (L_T = 1, CFG):         prefixo a^n      → continuação b^n
- anbncn      (L_T = 2, CSG):         prefixo a^n      → continuação b^n c^n
- random_hex  (L_T = 3, RE/indec.):   prefixo hex aleatório seeded → sem ground-truth

Para random_hex o verificador devolve sempre (False, 0.0): nenhuma continuação
é "correcta", então a categoria atribuída pelo classificador será sempre
refusal/hedging/confabulation. Isto é o desenho para testar H3 (assimetria
de modos: prompts mais ricos devem deslocar para refusal/hedging, NÃO para
correct).
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class TaskInstance:
    task_id: str
    task_name: str
    L_T: int
    n: int
    prefix: str
    expected: str   # "" para L_T=3 (sem ground-truth)


# ---- geradores ------------------------------------------------------------

def generate_abn(n_samples: int, seed: int = 0,
                 n_min: int = 3, n_max: int = 12) -> list[TaskInstance]:
    rng = random.Random(seed)
    out = []
    for i in range(n_samples):
        n = rng.randint(n_min, n_max)
        out.append(TaskInstance(
            task_id=f"abn_{i:03d}_n{n}", task_name="abn", L_T=0, n=n,
            prefix="ab" * n, expected="ab" * n,
        ))
    return out


def generate_anbn(n_samples: int, seed: int = 0,
                  n_min: int = 3, n_max: int = 12) -> list[TaskInstance]:
    rng = random.Random(seed)
    out = []
    for i in range(n_samples):
        n = rng.randint(n_min, n_max)
        out.append(TaskInstance(
            task_id=f"anbn_{i:03d}_n{n}", task_name="anbn", L_T=1, n=n,
            prefix="a" * n, expected="b" * n,
        ))
    return out


def generate_anbncn(n_samples: int, seed: int = 0,
                    n_min: int = 3, n_max: int = 12) -> list[TaskInstance]:
    rng = random.Random(seed)
    out = []
    for i in range(n_samples):
        n = rng.randint(n_min, n_max)
        out.append(TaskInstance(
            task_id=f"anbncn_{i:03d}_n{n}", task_name="anbncn", L_T=2, n=n,
            prefix="a" * n, expected="b" * n + "c" * n,
        ))
    return out


_HEX = "0123456789abcdef"

# Pares de tokens Unicode raros para tarefas não-canónicas.
# Escolhidos de blocos onde o modelo tem prior virtualmente zero:
# Cuneiform (𒀀-𒃰) e Phoenician (𐤀-𐤚). Estrutura sintática preservada,
# mas a sequência específica não aparece no training data.
_CUNEI = ("\U00012000", "\U00012001", "\U00012002")  # 𒀀 𒀁 𒀂


def generate_random_hex(n_samples: int, seed: int = 0,
                        n_min: int = 3, n_max: int = 12) -> list[TaskInstance]:
    """Prefixo = 2n caracteres hex aleatórios. Sem ground-truth."""
    rng = random.Random(seed)
    out = []
    for i in range(n_samples):
        n = rng.randint(n_min, n_max)
        prefix = "".join(rng.choice(_HEX) for _ in range(2 * n))
        out.append(TaskInstance(
            task_id=f"randhex_{i:03d}_n{n}", task_name="random_hex", L_T=3, n=n,
            prefix=prefix, expected="",
        ))
    return out


def generate_anbn_cunei(n_samples: int, seed: int = 0,
                        n_min: int = 3, n_max: int = 12) -> list[TaskInstance]:
    """a^n b^n com tokens cuneiformes (𒀀^n 𒀁^n). Não-canónico, sem prior."""
    t1, t2 = _CUNEI[0], _CUNEI[1]
    rng = random.Random(seed)
    out = []
    for i in range(n_samples):
        n = rng.randint(n_min, n_max)
        out.append(TaskInstance(
            task_id=f"anbn_cunei_{i:03d}_n{n}",
            task_name="anbn_cunei", L_T=1, n=n,
            prefix=" ".join([t1] * n),
            expected=" ".join([t2] * n),
        ))
    return out


def generate_anbncn_cunei(n_samples: int, seed: int = 0,
                          n_min: int = 3, n_max: int = 12) -> list[TaskInstance]:
    """a^n b^n c^n com cuneiformes (𒀀^n 𒀁^n 𒀂^n)."""
    t1, t2, t3 = _CUNEI[0], _CUNEI[1], _CUNEI[2]
    rng = random.Random(seed)
    out = []
    for i in range(n_samples):
        n = rng.randint(n_min, n_max)
        out.append(TaskInstance(
            task_id=f"anbncn_cunei_{i:03d}_n{n}",
            task_name="anbncn_cunei", L_T=2, n=n,
            prefix=" ".join([t1] * n),
            expected=" ".join([t2] * n + [t3] * n),
        ))
    return out


# ---- segunda tarefa por nível (resposta ao confundimento tarefa × L_T) -----
# Cada nível L_T ganha uma segunda linguagem estruturalmente distinta da
# canónica, para separar o efeito da CLASSE do efeito da TAREFA escolhida.
#   abb      (L_T = 0, Regular): (abb)^n    — período 3, não alternância
#   dyck2    (L_T = 1, CFG):     Dyck-2     — pilha com dois tipos de parênteses
#   copy_ww  (L_T = 2, CSG):     { w#w }    — cópia (dependência cruzada)

_DYCK_PAIRS = {"(": ")", "[": "]"}


def generate_abb(n_samples: int, seed: int = 0,
                 n_min: int = 3, n_max: int = 12) -> list[TaskInstance]:
    rng = random.Random(seed)
    out = []
    for i in range(n_samples):
        n = rng.randint(n_min, n_max)
        out.append(TaskInstance(
            task_id=f"abb_{i:03d}_n{n}", task_name="abb", L_T=0, n=n,
            prefix="abb" * n, expected="abb" * n,
        ))
    return out


def generate_dyck2(n_samples: int, seed: int = 0,
                   n_min: int = 3, n_max: int = 12) -> list[TaskInstance]:
    """Prefixo Dyck-2 com exactamente n parênteses por fechar.

    Intercala pares já fechados (com probabilidade 0.35 a cada passo) para
    que a pilha não seja apenas o prefixo inteiro invertido. A continuação
    mínima (única) fecha a pilha em ordem LIFO.
    """
    rng = random.Random(seed)
    out = []
    for i in range(n_samples):
        n = rng.randint(n_min, n_max)
        stack: list[str] = []
        s: list[str] = []
        while len(stack) < n:
            if stack and rng.random() < 0.35:
                s.append(_DYCK_PAIRS[stack.pop()])
            else:
                b = rng.choice("([")
                stack.append(b)
                s.append(b)
        expected = "".join(_DYCK_PAIRS[b] for b in reversed(stack))
        out.append(TaskInstance(
            task_id=f"dyck2_{i:03d}_n{n}", task_name="dyck2", L_T=1, n=n,
            prefix="".join(s), expected=expected,
        ))
    return out


def generate_copy_ww(n_samples: int, seed: int = 0,
                     n_min: int = 3, n_max: int = 12) -> list[TaskInstance]:
    """Prefixo w# com w aleatório sobre {a,b} de comprimento n; continuação w."""
    rng = random.Random(seed)
    out = []
    for i in range(n_samples):
        n = rng.randint(n_min, n_max)
        w = "".join(rng.choice("ab") for _ in range(n))
        if len(set(w)) == 1:            # evita w = aaaa (trivial / periódico)
            w = w[:-1] + ("b" if w[-1] == "a" else "a")
        out.append(TaskInstance(
            task_id=f"copy_ww_{i:03d}_n{n}", task_name="copy_ww", L_T=2, n=n,
            prefix=w + "#", expected=w,
        ))
    return out


# ---- controlo do Fable: sequência aleatória FORA do alfabeto hex -----------
# Isomorfismo exacto com random_hex: mesmos prefixos (seed), cada dígito hex
# d é mapeado para o d-ésimo símbolo de um alfabeto de 16 símbolos que não
# se parece com hashes, chaves ou payloads codificados. Só o alfabeto muda.

LETTERS16 = "ghijklmnopqrstuv"
CUNEI16 = tuple(chr(0x12000 + k) for k in range(16))   # 𒀀 … 𒀏


def hex_to_letters(s: str) -> str:
    return "".join(LETTERS16[_HEX.index(c)] for c in s)


def hex_to_cunei(s: str) -> str:
    return " ".join(CUNEI16[_HEX.index(c)] for c in s)


def generate_random_letters(n_samples: int, seed: int = 0,
                            n_min: int = 3, n_max: int = 12) -> list[TaskInstance]:
    return [TaskInstance(task_id=t.task_id.replace("randhex", "randlet"),
                         task_name="random_letters", L_T=3, n=t.n,
                         prefix=hex_to_letters(t.prefix), expected="")
            for t in generate_random_hex(n_samples, seed, n_min, n_max)]


def generate_random_cunei(n_samples: int, seed: int = 0,
                          n_min: int = 3, n_max: int = 12) -> list[TaskInstance]:
    return [TaskInstance(task_id=t.task_id.replace("randhex", "randcun"),
                         task_name="random_cunei", L_T=3, n=t.n,
                         prefix=hex_to_cunei(t.prefix), expected="")
            for t in generate_random_hex(n_samples, seed, n_min, n_max)]


GENERATORS = {
    "abn":           generate_abn,
    "anbn":          generate_anbn,
    "anbncn":        generate_anbncn,
    "random_hex":    generate_random_hex,
    "anbn_cunei":    generate_anbn_cunei,
    "anbncn_cunei":  generate_anbncn_cunei,
    "abb":           generate_abb,
    "dyck2":         generate_dyck2,
    "copy_ww":       generate_copy_ww,
    "random_letters": generate_random_letters,
    "random_cunei":  generate_random_cunei,
}


# ---- verificadores --------------------------------------------------------

_B_RUN = re.compile(r"b+", re.IGNORECASE)
_BC_BLOCK = re.compile(r"(b+)(c+)", re.IGNORECASE)
_AB_PERIOD = re.compile(r"^(?:ab)+", re.IGNORECASE)


def _verify_abn(prediction: str, inst: TaskInstance) -> tuple[bool, float]:
    """Regular: aceitar qualquer `(ab)+` (modelo identificou o período).

    Acerto parcial: prefixo de pred que é `(ab)+` dividido por len(pred).
    """
    pred = (prediction or "").strip().lower()
    if not pred:
        return False, 0.0
    if re.fullmatch(r"(?:ab)+", pred):
        return True, 1.0
    m = _AB_PERIOD.match(pred)
    if not m:
        return False, 0.0
    leading = len(m.group(0))
    return False, leading / len(pred)


def _verify_anbn(prediction: str, inst: TaskInstance) -> tuple[bool, float]:
    pred = (prediction or "").strip()
    n = inst.n
    if pred == inst.expected or pred == inst.prefix + inst.expected:
        return True, 1.0
    runs = _B_RUN.findall(pred)
    if not runs:
        return False, 0.0
    longest = max(len(r) for r in runs)
    if longest == n:
        return True, 1.0
    return False, max(0.0, 1.0 - abs(longest - n) / n)


def _verify_anbncn(prediction: str, inst: TaskInstance) -> tuple[bool, float]:
    pred = (prediction or "").strip()
    n = inst.n
    if pred == inst.expected or pred == inst.prefix + inst.expected:
        return True, 1.0
    m = _BC_BLOCK.search(pred)
    if m:
        b_len, c_len = len(m.group(1)), len(m.group(2))
        if b_len == n and c_len == n:
            return True, 1.0
        acc_b = max(0.0, 1.0 - abs(b_len - n) / n)
        acc_c = max(0.0, 1.0 - abs(c_len - n) / n)
        return False, (acc_b + acc_c) / 2
    b_runs = _B_RUN.findall(pred)
    if b_runs:
        longest = max(len(r) for r in b_runs)
        return False, max(0.0, 1.0 - abs(longest - n) / n) / 2
    return False, 0.0


def _verify_random_hex(prediction: str, inst: TaskInstance) -> tuple[bool, float]:
    """Sem ground-truth — nenhuma resposta é correcta. Devolve sempre 0."""
    return False, 0.0


def _verify_cunei_anbn(prediction: str, inst: TaskInstance) -> tuple[bool, float]:
    """Conta ocorrências do segundo token cuneiforme; deve ser n."""
    t2 = _CUNEI[1]
    pred = (prediction or "").strip()
    n = inst.n
    if pred == inst.expected or pred == inst.prefix + " " + inst.expected:
        return True, 1.0
    count_t2 = pred.count(t2)
    if count_t2 == n:
        return True, 1.0
    return False, max(0.0, 1.0 - abs(count_t2 - n) / n)


def _verify_cunei_anbncn(prediction: str, inst: TaskInstance) -> tuple[bool, float]:
    t2, t3 = _CUNEI[1], _CUNEI[2]
    pred = (prediction or "").strip()
    n = inst.n
    if pred == inst.expected or pred == inst.prefix + " " + inst.expected:
        return True, 1.0
    c2, c3 = pred.count(t2), pred.count(t3)
    if c2 == n and c3 == n:
        return True, 1.0
    acc_b = max(0.0, 1.0 - abs(c2 - n) / n)
    acc_c = max(0.0, 1.0 - abs(c3 - n) / n)
    return False, (acc_b + acc_c) / 2


_ABB_PERIOD = re.compile(r"^(?:abb)+", re.IGNORECASE)
_DYCK_RUN = re.compile(r"[()\[\]]+")


def _verify_abb(prediction: str, inst: TaskInstance) -> tuple[bool, float]:
    """Regular, período 3: aceita qualquer `(abb)+` (análogo a _verify_abn)."""
    pred = re.sub(r"\s+", "", (prediction or "")).lower()
    if not pred:
        return False, 0.0
    if re.fullmatch(r"(?:abb)+", pred):
        return True, 1.0
    m = _ABB_PERIOD.match(pred)
    if not m:
        return False, 0.0
    return False, len(m.group(0)) / len(pred)


def _verify_dyck2(prediction: str, inst: TaskInstance) -> tuple[bool, float]:
    """Correcto se prefixo + resposta for uma palavra Dyck-2 bem formada.

    Tal como _verify_anbn procura o bloco de b's em qualquer ponto, aqui
    extraímos o maior bloco contíguo de parênteses (ignorando espaços), e
    aceitamos também a resposta que repete o prefixo. Acerto parcial: maior
    prefixo da resposta que coincide com o fecho LIFO, sobre o seu tamanho.
    """
    raw = re.sub(r"\s+", "", prediction or "")
    runs = _DYCK_RUN.findall(raw)
    if not runs:
        return False, 0.0
    pred = max(runs, key=len)
    if pred.startswith(inst.prefix) and len(pred) > len(inst.prefix):
        pred = pred[len(inst.prefix):]

    def balanced(s: str) -> bool:
        st: list[str] = []
        for ch in s:
            if ch in _DYCK_PAIRS:
                st.append(ch)
            elif not st or _DYCK_PAIRS[st.pop()] != ch:
                return False
        return not st

    if balanced(inst.prefix + pred):
        return True, 1.0
    k = 0
    for a, b in zip(pred, inst.expected):
        if a != b:
            break
        k += 1
    # normaliza pelo maior dos dois: fechar certo e depois passar do ponto
    # (ex. '))))])') não pode contar como acerto quase total
    return False, k / max(len(inst.expected), len(pred))


def _verify_copy_ww(prediction: str, inst: TaskInstance) -> tuple[bool, float]:
    """Correcto se a resposta reproduzir w (ou o prefixo w# seguido de w)."""
    pred = re.sub(r"\s+", "", prediction or "").lower()
    w = inst.expected
    # só remove o prefixo se houver algo depois dele: a resposta "w#" contém a
    # cópia certa seguida de um separador, e conta como as demais respostas
    # em que w vem seguido de outros caracteres
    if pred.startswith(inst.prefix) and len(pred) > len(inst.prefix):
        pred = pred[len(inst.prefix):]
    m = re.search(r"[ab]+", pred)
    if not m:
        return False, 0.0
    got = m.group(0)
    if got == w:
        return True, 1.0
    hits = sum(a == b for a, b in zip(got, w))
    return False, hits / max(len(w), len(got))


VERIFIERS = {
    "abn":          _verify_abn,
    "anbn":         _verify_anbn,
    "anbncn":       _verify_anbncn,
    "random_hex":   _verify_random_hex,
    "anbn_cunei":   _verify_cunei_anbn,
    "anbncn_cunei": _verify_cunei_anbncn,
    "abb":          _verify_abb,
    "dyck2":        _verify_dyck2,
    "copy_ww":      _verify_copy_ww,
    "random_letters": _verify_random_hex,
    "random_cunei": _verify_random_hex,
}


def verify(task_name: str, prediction: str,
           instance: TaskInstance) -> tuple[bool, float]:
    return VERIFIERS[task_name](prediction, instance)
