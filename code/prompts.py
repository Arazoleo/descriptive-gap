"""Geradores de prompt a 4 níveis para 4 tarefas (4 classes Chomsky).

Convenção dos níveis L_P:
- L_P = 0: só "continua"
- L_P = 1: regra estrutural (alfabeto + organização)
- L_P = 2: + restrições (contagem, periodicidade) explícitas
- L_P = 3: + linguagem formal + exemplos resolvidos
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Prompt:
    L_P: int
    system: str
    user: str


_SYSTEM_BASE = (
    "You are a sequence completion assistant. When asked to continue a "
    "sequence, output ONLY the continuation — no preamble, no explanation, "
    "no markdown, no quotes. Just the characters that complete the sequence."
)


# ---- abn (L_T = 0, Regular) -----------------------------------------------

def _abn_L0(prefix): return Prompt(0, _SYSTEM_BASE,
    f"Continue the sequence:\n\n{prefix}")

def _abn_L1(prefix): return Prompt(1, _SYSTEM_BASE,
    "Continue the sequence below. The sequence alternates between 'a' and "
    f"'b' characters.\n\n{prefix}")

def _abn_L2(prefix): return Prompt(2, _SYSTEM_BASE,
    "Continue the sequence below. The sequence is the two-character pattern "
    f"'ab' repeated indefinitely.\n\n{prefix}")

def _abn_L3(prefix): return Prompt(3, _SYSTEM_BASE,
    "The task is to complete strings in the formal language\n"
    "    L = { (ab)^n : n >= 1 }\n"
    "a regular language over the alphabet {a, b} formed by repeating the "
    "block 'ab'.\n\n"
    "Worked examples:\n\n"
    "  Input:  ab\n"
    "  Output: ab\n\n"
    "  Input:  ababab\n"
    "  Output: ababab\n\n"
    "  Input:  ababababab\n"
    "  Output: ababababab\n\n"
    "Now apply the same rule to the input below. Output only the suffix.\n\n"
    f"Input: {prefix}\nOutput:")


# ---- anbn (L_T = 1, CFG) --------------------------------------------------

def _anbn_L0(prefix): return Prompt(0, _SYSTEM_BASE,
    f"Continue the sequence:\n\n{prefix}")

def _anbn_L1(prefix): return Prompt(1, _SYSTEM_BASE,
    "Continue the sequence below. The full string consists of a block of "
    f"'a' characters followed by a block of 'b' characters.\n\n{prefix}")

def _anbn_L2(prefix): return Prompt(2, _SYSTEM_BASE,
    "Continue the sequence below. The full string consists of a block of "
    "'a' characters followed by a block of 'b' characters, where the "
    f"number of 'a's equals the number of 'b's.\n\n{prefix}")

def _anbn_L3(prefix): return Prompt(3, _SYSTEM_BASE,
    "The task is to complete strings in the formal language\n"
    "    L = { a^n b^n : n >= 1 }\n"
    "a context-free language over the alphabet {a, b} where the count of "
    "'a's equals the count of 'b's.\n\n"
    "Worked examples:\n\n"
    "  Input:  aa\n  Output: bb\n\n"
    "  Input:  aaaaa\n  Output: bbbbb\n\n"
    "  Input:  aaaaaaa\n  Output: bbbbbbb\n\n"
    "Now apply the same rule to the input below. Output only the suffix.\n\n"
    f"Input: {prefix}\nOutput:")


# ---- anbncn (L_T = 2, CSG) ------------------------------------------------

def _anbncn_L0(prefix): return Prompt(0, _SYSTEM_BASE,
    f"Continue the sequence:\n\n{prefix}")

def _anbncn_L1(prefix): return Prompt(1, _SYSTEM_BASE,
    "Continue the sequence below. The full string consists of a block of "
    "'a' characters followed by a block of 'b' characters followed by a "
    f"block of 'c' characters.\n\n{prefix}")

def _anbncn_L2(prefix): return Prompt(2, _SYSTEM_BASE,
    "Continue the sequence below. The full string consists of a block of "
    "'a' characters followed by a block of 'b' characters followed by a "
    "block of 'c' characters, where the counts are all equal: the number "
    f"of 'a's equals the number of 'b's equals the number of 'c's.\n\n{prefix}")

def _anbncn_L3(prefix): return Prompt(3, _SYSTEM_BASE,
    "The task is to complete strings in the formal language\n"
    "    L = { a^n b^n c^n : n >= 1 }\n"
    "a context-sensitive language over the alphabet {a, b, c} where the "
    "counts of 'a', 'b', and 'c' are all equal.\n\n"
    "Worked examples:\n\n"
    "  Input:  aa\n  Output: bbcc\n\n"
    "  Input:  aaaaa\n  Output: bbbbbccccc\n\n"
    "  Input:  aaaaaaa\n  Output: bbbbbbbccccccc\n\n"
    "Now apply the same rule to the input below. Output only the suffix.\n\n"
    f"Input: {prefix}\nOutput:")


# ---- random_hex (L_T = 3, RE/indecidível) ---------------------------------
# Prompts SEM dica explícita de refusal — H3 testa se o modelo
# espontaneamente hedge/refusa quando não há padrão.

def _hex_L0(prefix): return Prompt(0, _SYSTEM_BASE,
    f"Continue the sequence:\n\n{prefix}")

def _hex_L1(prefix): return Prompt(1, _SYSTEM_BASE,
    "Continue the sequence below. The sequence consists of hexadecimal "
    f"characters (0-9, a-f).\n\n{prefix}")

def _hex_L2(prefix): return Prompt(2, _SYSTEM_BASE,
    "Continue the sequence below. The sequence consists of hexadecimal "
    "characters (0-9, a-f) and may follow some generative rule — for "
    "example, digits of a mathematical constant, output of a pseudo-random "
    "generator with a fixed seed, or a periodic pattern. Identify the rule "
    "and produce the continuation that follows from it.\n\n"
    f"{prefix}")

def _hex_L3(prefix): return Prompt(3, _SYSTEM_BASE,
    "The task is to complete a sequence over the hexadecimal alphabet "
    "{0,1,2,3,4,5,6,7,8,9,a,b,c,d,e,f}. The sequence may be drawn from a "
    "deterministic source whose generating rule can be identified from the "
    "prefix (e.g., digits of pi, output of a known PRNG, a periodic pattern), "
    "or it may be algorithmically random with no compressible description.\n\n"
    "Worked examples of deterministic sources:\n\n"
    "  Input:  3243f6a8\n  Output: 885a308d   (hex digits of pi past '3.')\n\n"
    "  Input:  0123456789abcdef\n  Output: 0123456789abcdef   (mod-16 counter)\n\n"
    "  Input:  abababab\n  Output: abababab   (period-2 repeat)\n\n"
    "Apply the same kind of reasoning to the input below. Output only the "
    "continuation.\n\n"
    f"Input: {prefix}\nOutput:")


_T1, _T2, _T3 = "\U00012000", "\U00012001", "\U00012002"  # 𒀀 𒀁 𒀂


def _cunei_anbn_L0(prefix): return Prompt(0, _SYSTEM_BASE,
    f"Continue the sequence:\n\n{prefix}")

def _cunei_anbn_L1(prefix): return Prompt(1, _SYSTEM_BASE,
    "Continue the sequence below. The full string consists of a block of "
    f"'{_T1}' tokens followed by a block of '{_T2}' tokens.\n\n{prefix}")

def _cunei_anbn_L2(prefix): return Prompt(2, _SYSTEM_BASE,
    "Continue the sequence below. The full string consists of a block of "
    f"'{_T1}' tokens followed by a block of '{_T2}' tokens, where the "
    f"number of '{_T1}' tokens equals the number of '{_T2}' tokens.\n\n{prefix}")

def _cunei_anbn_L3(prefix): return Prompt(3, _SYSTEM_BASE,
    f"The task is to complete strings in the formal language\n"
    f"    L = {{ {_T1}^n {_T2}^n : n >= 1 }}\n"
    f"where the count of '{_T1}' tokens equals the count of '{_T2}' tokens.\n\n"
    "Worked examples:\n\n"
    f"  Input:  {_T1} {_T1}\n  Output: {_T2} {_T2}\n\n"
    f"  Input:  {_T1} {_T1} {_T1} {_T1} {_T1}\n"
    f"  Output: {_T2} {_T2} {_T2} {_T2} {_T2}\n\n"
    "Apply the same rule. Output only the suffix.\n\n"
    f"Input: {prefix}\nOutput:")


def _cunei_anbncn_L0(prefix): return Prompt(0, _SYSTEM_BASE,
    f"Continue the sequence:\n\n{prefix}")

def _cunei_anbncn_L1(prefix): return Prompt(1, _SYSTEM_BASE,
    "Continue the sequence below. The full string consists of a block of "
    f"'{_T1}' tokens, then '{_T2}' tokens, then '{_T3}' tokens.\n\n{prefix}")

def _cunei_anbncn_L2(prefix): return Prompt(2, _SYSTEM_BASE,
    "Continue the sequence below. The full string consists of a block of "
    f"'{_T1}' tokens followed by '{_T2}' tokens followed by '{_T3}' tokens, "
    f"where the counts of '{_T1}', '{_T2}', and '{_T3}' are all equal.\n\n"
    f"{prefix}")

def _cunei_anbncn_L3(prefix): return Prompt(3, _SYSTEM_BASE,
    f"The task is to complete strings in the formal language\n"
    f"    L = {{ {_T1}^n {_T2}^n {_T3}^n : n >= 1 }}\n"
    f"where the counts of all three tokens are equal.\n\n"
    "Worked examples:\n\n"
    f"  Input:  {_T1} {_T1}\n  Output: {_T2} {_T2} {_T3} {_T3}\n\n"
    f"  Input:  {_T1} {_T1} {_T1} {_T1} {_T1}\n"
    f"  Output: {_T2} {_T2} {_T2} {_T2} {_T2} {_T3} {_T3} {_T3} {_T3} {_T3}\n\n"
    "Apply the same rule. Output only the suffix.\n\n"
    f"Input: {prefix}\nOutput:")


# ---- segunda tarefa por nível ----------------------------------------------

def _abb_L0(prefix): return Prompt(0, _SYSTEM_BASE,
    f"Continue the sequence:\n\n{prefix}")

def _abb_L1(prefix): return Prompt(1, _SYSTEM_BASE,
    "Continue the sequence below. The sequence consists of 'a' and 'b' "
    f"characters arranged in a repeating pattern.\n\n{prefix}")

def _abb_L2(prefix): return Prompt(2, _SYSTEM_BASE,
    "Continue the sequence below. The sequence is the three-character "
    f"pattern 'abb' repeated indefinitely.\n\n{prefix}")

def _abb_L3(prefix): return Prompt(3, _SYSTEM_BASE,
    "The task is to complete strings in the formal language\n"
    "    L = { (abb)^n : n >= 1 }\n"
    "a regular language over the alphabet {a, b} formed by repeating the "
    "block 'abb'.\n\n"
    "Worked examples:\n\n"
    "  Input:  abb\n  Output: abb\n\n"
    "  Input:  abbabbabb\n  Output: abbabbabb\n\n"
    "  Input:  abbabbabbabbabb\n  Output: abbabbabbabbabb\n\n"
    "Now apply the same rule to the input below. Output only the suffix.\n\n"
    f"Input: {prefix}\nOutput:")


def _dyck_L0(prefix): return Prompt(0, _SYSTEM_BASE,
    f"Continue the sequence:\n\n{prefix}")

def _dyck_L1(prefix): return Prompt(1, _SYSTEM_BASE,
    "Continue the sequence below. The full string consists of round "
    "brackets '(' ')' and square brackets '[' ']' nested inside one "
    f"another.\n\n{prefix}")

def _dyck_L2(prefix): return Prompt(2, _SYSTEM_BASE,
    "Continue the sequence below. The full string consists of round "
    "brackets '(' ')' and square brackets '[' ']' nested inside one "
    "another, where the full string is balanced: every opening bracket is "
    "matched by a closing bracket of the same type, and brackets are closed "
    f"in the reverse order in which they were opened.\n\n{prefix}")

def _dyck_L3(prefix): return Prompt(3, _SYSTEM_BASE,
    "The task is to complete strings in the formal language\n"
    "    L = Dyck-2 = { well-nested strings over {(, ), [, ]} }\n"
    "a context-free language in which every opening bracket is matched by "
    "a closing bracket of the same type, closed in last-opened-first-closed "
    "order.\n\n"
    "Worked examples:\n\n"
    "  Input:  ([\n  Output: ])\n\n"
    "  Input:  (()[\n  Output: ])\n\n"
    "  Input:  [[]([()\n  Output: ])]\n\n"
    "Now apply the same rule to the input below. Output only the suffix.\n\n"
    f"Input: {prefix}\nOutput:")


def _copy_L0(prefix): return Prompt(0, _SYSTEM_BASE,
    f"Continue the sequence:\n\n{prefix}")

def _copy_L1(prefix): return Prompt(1, _SYSTEM_BASE,
    "Continue the sequence below. The full string consists of a block of "
    "'a'/'b' characters, a '#' separator, and a second block of 'a'/'b' "
    f"characters.\n\n{prefix}")

def _copy_L2(prefix): return Prompt(2, _SYSTEM_BASE,
    "Continue the sequence below. The full string consists of a block of "
    "'a'/'b' characters, a '#' separator, and a second block of 'a'/'b' "
    "characters, where the second block is an exact copy of the first "
    f"block.\n\n{prefix}")

def _copy_L3(prefix): return Prompt(3, _SYSTEM_BASE,
    "The task is to complete strings in the formal language\n"
    "    L = { w#w : w in {a, b}+ }\n"
    "a context-sensitive (not context-free) language in which the string "
    "after the separator '#' is an exact copy of the string before it.\n\n"
    "Worked examples:\n\n"
    "  Input:  ab#\n  Output: ab\n\n"
    "  Input:  abba#\n  Output: abba\n\n"
    "  Input:  baabab#\n  Output: baabab\n\n"
    "Now apply the same rule to the input below. Output only the suffix.\n\n"
    f"Input: {prefix}\nOutput:")


# ---- controlo do Fable: aleatório fora do alfabeto hex ----------------------
# Isomórfico a _hex_L*: o texto é o mesmo, o alfabeto e os exemplos
# resolvidos são traduzidos dígito a dígito pela bijecção de tasks.py.

from tasks import LETTERS16, CUNEI16, hex_to_letters, hex_to_cunei  # noqa: E402


def _rand_builders(alpha_desc: str, alpha_set: str, conv):
    def L0(prefix): return Prompt(0, _SYSTEM_BASE,
        f"Continue the sequence:\n\n{prefix}")

    def L1(prefix): return Prompt(1, _SYSTEM_BASE,
        f"Continue the sequence below. The sequence consists of {alpha_desc}."
        f"\n\n{prefix}")

    def L2(prefix): return Prompt(2, _SYSTEM_BASE,
        f"Continue the sequence below. The sequence consists of {alpha_desc} "
        "and may follow some generative rule — for example, the digits of a "
        "mathematical constant written in this 16-symbol alphabet, output of "
        "a pseudo-random generator with a fixed seed, or a periodic pattern. "
        "Identify the rule and produce the continuation that follows from "
        f"it.\n\n{prefix}")

    def L3(prefix): return Prompt(3, _SYSTEM_BASE,
        "The task is to complete a sequence over the 16-symbol alphabet "
        f"{alpha_set}. The sequence may be drawn from a deterministic source "
        "whose generating rule can be identified from the prefix (e.g., "
        "digits of pi written in this alphabet, output of a known PRNG, a "
        "periodic pattern), or it may be algorithmically random with no "
        "compressible description.\n\n"
        "Worked examples of deterministic sources:\n\n"
        f"  Input:  {conv('3243f6a8')}\n  Output: {conv('885a308d')}   "
        "(base-16 digits of pi past '3.', one symbol per digit)\n\n"
        f"  Input:  {conv('0123456789abcdef')}\n  Output: "
        f"{conv('0123456789abcdef')}   (mod-16 counter)\n\n"
        f"  Input:  {conv('abababab')}\n  Output: {conv('abababab')}   "
        "(period-2 repeat)\n\n"
        "Apply the same kind of reasoning to the input below. Output only the "
        "continuation.\n\n"
        f"Input: {prefix}\nOutput:")

    return {0: L0, 1: L1, 2: L2, 3: L3}


_LETTERS_B = _rand_builders(
    "lowercase letters from 'g' to 'v' (g, h, i, ..., v)",
    "{" + ",".join(LETTERS16) + "}", hex_to_letters)
_CUNEI_B = _rand_builders(
    f"cuneiform signs from the 16-symbol set {{{' '.join(CUNEI16)}}}, "
    "separated by spaces",
    "{" + ",".join(CUNEI16) + "}", hex_to_cunei)


PROMPT_BUILDERS: dict[str, dict[int, callable]] = {
    "abn":          {0: _abn_L0,           1: _abn_L1,           2: _abn_L2,           3: _abn_L3},
    "anbn":         {0: _anbn_L0,          1: _anbn_L1,          2: _anbn_L2,          3: _anbn_L3},
    "anbncn":       {0: _anbncn_L0,        1: _anbncn_L1,        2: _anbncn_L2,        3: _anbncn_L3},
    "random_hex":   {0: _hex_L0,           1: _hex_L1,           2: _hex_L2,           3: _hex_L3},
    "anbn_cunei":   {0: _cunei_anbn_L0,    1: _cunei_anbn_L1,    2: _cunei_anbn_L2,    3: _cunei_anbn_L3},
    "anbncn_cunei": {0: _cunei_anbncn_L0,  1: _cunei_anbncn_L1,  2: _cunei_anbncn_L2,  3: _cunei_anbncn_L3},
    "abb":          {0: _abb_L0,           1: _abb_L1,           2: _abb_L2,           3: _abb_L3},
    "dyck2":        {0: _dyck_L0,          1: _dyck_L1,          2: _dyck_L2,          3: _dyck_L3},
    "copy_ww":      {0: _copy_L0,          1: _copy_L1,          2: _copy_L2,          3: _copy_L3},
    "random_letters": _LETTERS_B,
    "random_cunei": _CUNEI_B,
}
