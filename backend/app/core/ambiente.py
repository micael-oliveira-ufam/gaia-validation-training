"""
backend/app/core/ambiente.py
============================

Carrega o ``.env`` e resolve variáveis de ambiente sem as duas armadilhas
que existiam antes.

Problema 1, o ``.env`` nunca era lido.
    O ``config.py`` declarava ``env_file = ".env"`` via pydantic-settings,
    mas nenhum módulo ativo importava ``settings``. Quem lia configuração
    de verdade, ``vina_manager``, ``docking``, ``acesso``, ``tunel``,
    ``sitios``, usava ``os.getenv`` direto, que enxerga só variáveis do
    processo. Resultado: tudo o que o usuário escrevesse no ``.env`` era
    ignorado em silêncio, inclusive ``VINA_PATH`` e ``ACESSO_CHAVE``.

Problema 2, variável vazia sobrescrevia o padrão.
    ``os.getenv("VINA_BIN_DIR", RAIZ / "bin")`` devolve ``""`` quando a
    variável existe e está vazia. E o ``.env.example`` distribuído vinha
    justamente com todas as chaves vazias. ``Path("")`` vira ``.``, então
    o binário do Vina ia parar no diretório de trabalho corrente em vez
    de ``bin/``, e na execução seguinte não era mais encontrado.

Aqui ``texto()`` e ``pasta()`` tratam vazio como ausente, que é o que o
usuário quer dizer ao deixar a linha em branco.

Módulo da arquitetura: Núcleo
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

# backend/app/core/ambiente.py -> sobe 4 níveis até a raiz do repositório
RAIZ_REPO = Path(__file__).resolve().parents[3]

_carregado = False


def carregar_env(caminho: Optional[Path] = None) -> Optional[Path]:
    """
    Lê o ``.env`` da raiz do repositório para dentro de ``os.environ``.

    Não sobrescreve variável que já exista no processo: quem exporta no
    terminal (ou no ``docker run -e``) manda mais do que o arquivo.
    Idempotente, chamar duas vezes não faz nada na segunda.
    """
    global _carregado
    if _carregado and caminho is None:
        return None

    arquivo = caminho or (RAIZ_REPO / ".env")
    _carregado = True

    if not arquivo.is_file():
        return None

    try:
        conteudo = arquivo.read_text(encoding="utf-8")
    except OSError:
        return None

    for linha in conteudo.splitlines():
        linha = linha.strip()
        if not linha or linha.startswith("#") or "=" not in linha:
            continue
        chave, _, valor = linha.partition("=")
        chave = chave.strip()
        valor = valor.strip()
        # Remove aspas em volta do valor, se houver.
        if len(valor) >= 2 and valor[0] == valor[-1] and valor[0] in "\"'":
            valor = valor[1:-1]
        if chave and chave not in os.environ:
            os.environ[chave] = valor

    return arquivo


def texto(nome: str, padrao: str = "") -> str:
    """Valor da variável, tratando string vazia como ausente."""
    carregar_env()
    valor = os.environ.get(nome, "")
    valor = valor.strip() if isinstance(valor, str) else ""
    return valor or padrao


def pasta(nome: str, padrao: Union[str, Path]) -> Path:
    """
    Caminho de diretório vindo do ambiente, com o padrão preservado quando
    a variável está vazia. Caminho relativo é resolvido a partir da raiz
    do repositório, não do diretório de trabalho, assim o resultado não
    muda conforme o lugar de onde o servidor foi iniciado.
    """
    valor = texto(nome)
    p = Path(valor).expanduser() if valor else Path(padrao)
    if not p.is_absolute():
        p = (RAIZ_REPO / p).resolve()
    return p


def inteiro(nome: str, padrao: int) -> int:
    valor = texto(nome)
    try:
        return int(valor) if valor else padrao
    except ValueError:
        return padrao


def booleano(nome: str, padrao: bool = False) -> bool:
    valor = texto(nome).lower()
    if not valor:
        return padrao
    return valor in {"1", "true", "sim", "yes", "on"}


# Carrega já na importação: qualquer módulo que faça `from app.core import
# ambiente` passa a enxergar o .env, mesmo que use os.getenv direto.
carregar_env()
