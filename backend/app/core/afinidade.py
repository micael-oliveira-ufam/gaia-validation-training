"""
backend/app/core/afinidade.py
=============================

Modelo substituto (surrogate) da afinidade de docking molecular, alvo atual:
tyrosyl-tRNA synthetase de Leishmania donovani (PDB 5USF, AutoDock Vina).

Para que serve: o docking custa segundos por molécula; um modelo treinado nos
~195 mil resultados já calculados responde em microssegundos e pode entrar (a)
como característica do QSAR e (b) como termo da recompensa do gerador por RL,
onde moléculas novas, que nunca passaram pelo docking, precisam de um número.

Formato em disco (uma PASTA, sem pickle, para abrir em ambientes diferentes
sem conflito de versões): ``meta.json`` + ``modelo.json`` (XGBoost) ou
``modelo.pt`` (MLP em PyTorch, só pesos). ``AfinidadePrevista.carregar(pasta)``
lê qualquer um dos dois.

Convenção: afinidade em kcal/mol, MAIS NEGATIVA = encaixe melhor. A
``desejabilidade`` converte em [0, 1] para a recompensa.

Limite honesto: é uma previsão do que o Vina daria, não da afinidade real.
O docking já é aproximado; o substituto herda esse erro e soma o seu.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

N_BITS = 2048
RAIO = 2
NOMES_DESCRITORES = ["atomos_pesados", "massa", "logp", "tpsa", "doadores_h", "aceitadores_h",
                     "ligacoes_rotaveis", "aneis", "aneis_aromaticos", "fracao_csp3"]

# Faixa usada para transformar afinidade em desejabilidade: -5 kcal/mol é
# encaixe fraco (0), -11 ou melhor é muito bom (1). Ajustável pelo chamador.
AFINIDADE_FRACA = -5.0
AFINIDADE_FORTE = -11.0


def desejabilidade(afinidade: Optional[float], fraca: float = AFINIDADE_FRACA,
                   forte: float = AFINIDADE_FORTE) -> float:
    """Mapeia kcal/mol em [0, 1] (linear, truncado). None/NaN → 0."""
    if afinidade is None or not np.isfinite(afinidade):
        return 0.0
    return float(min(1.0, max(0.0, (fraca - afinidade) / (fraca - forte))))


def _gerador_morgan():
    from rdkit.Chem import rdFingerprintGenerator
    return rdFingerprintGenerator.GetMorganGenerator(radius=RAIO, fpSize=N_BITS)


def featurizar_mol(mol, gerador=None) -> Optional[np.ndarray]:
    """Vetor float32: contagens de Morgan (log1p) + descritores globais."""
    from rdkit.Chem import Descriptors, Crippen, Lipinski, rdMolDescriptors
    if mol is None:
        return None
    gerador = gerador or _gerador_morgan()
    try:
        fp = gerador.GetCountFingerprintAsNumPy(mol).astype(np.float32)
        d = [mol.GetNumHeavyAtoms(), Descriptors.MolWt(mol), Crippen.MolLogP(mol),
             rdMolDescriptors.CalcTPSA(mol), Lipinski.NumHDonors(mol),
             Lipinski.NumHAcceptors(mol), rdMolDescriptors.CalcNumRotatableBonds(mol),
             rdMolDescriptors.CalcNumRings(mol), rdMolDescriptors.CalcNumAromaticRings(mol),
             rdMolDescriptors.CalcFractionCSP3(mol)]
    except Exception:  # noqa: BLE001 — molécula que o RDKit não consegue descrever vale como inválida
        return None
    return np.concatenate([np.log1p(fp), np.asarray(d, dtype=np.float32)])


def _canonico_maior_fragmento(smiles: str):
    """Mol do maior fragmento, neutralizado (mesma regra do cruzamento com o docking)."""
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    m = Chem.MolFromSmiles(smiles) if smiles else None
    if m is None:
        return None
    try:
        m = rdMolStandardize.LargestFragmentChooser().choose(m)
        m = rdMolStandardize.Uncharger().uncharge(m)
    except Exception:  # noqa: BLE001 — se a padronização falhar, usa a molécula como veio
        pass
    return m


def featurizar_smiles(smiles_lista: Sequence[str]) -> tuple:
    """(matriz float32 [n_válidos, d], índices dos válidos na lista de entrada)."""
    g = _gerador_morgan()
    linhas, idx = [], []
    for i, s in enumerate(smiles_lista):
        v = featurizar_mol(_canonico_maior_fragmento(s), g)
        if v is not None:
            linhas.append(v)
            idx.append(i)
    if not linhas:
        return np.zeros((0, N_BITS + len(NOMES_DESCRITORES)), dtype=np.float32), []
    return np.vstack(linhas), idx


class MLPAfinidade:
    """Rede densa pequena (PyTorch). Treino e inferência na GPU quando houver."""

    def __init__(self, n_entrada: int, ocultas=(512, 256), dropout: float = 0.2):
        import torch.nn as nn
        camadas, anterior = [], n_entrada
        for h in ocultas:
            camadas += [nn.Linear(anterior, h), nn.ReLU(), nn.Dropout(dropout)]
            anterior = h
        camadas.append(nn.Linear(anterior, 1))
        self.rede = nn.Sequential(*camadas)


class AfinidadePrevista:
    """Carrega a pasta exportada e prevê a afinidade (kcal/mol) de SMILES."""

    def __init__(self, meta: Dict[str, Any], modelo: Any, dispositivo: str = "cpu"):
        self.meta = meta
        self.modelo = modelo
        self.dispositivo = dispositivo
        self.nome = f"{meta.get('tipo')} · {meta.get('alvo', '')}"
        self._cache: Dict[str, Optional[float]] = {}

    @classmethod
    def carregar(cls, pasta, dispositivo: str = "cpu") -> "AfinidadePrevista":
        pasta = Path(pasta)
        meta = json.loads((pasta / "meta.json").read_text(encoding="utf-8"))
        if meta["tipo"] == "xgboost":
            import xgboost as xgb
            m = xgb.XGBRegressor()
            m.load_model(str(pasta / "modelo.json"))
            return cls(meta, m, "cpu")
        if meta["tipo"] == "mlp":
            import torch
            mlp = MLPAfinidade(meta["n_entrada"], tuple(meta["ocultas"]), meta.get("dropout", 0.2))
            # weights_only=True: o arquivo só tem tensores, e sem esta trava
            # `torch.load` desserializa pickle arbitrário — um modelo.pt
            # trocado por terceiro executaria código ao ser carregado.
            mlp.rede.load_state_dict(
                torch.load(pasta / "modelo.pt", map_location="cpu",
                           weights_only=True))
            mlp.rede.eval().to(dispositivo)
            return cls(meta, mlp, dispositivo)
        raise ValueError(f"Tipo de modelo desconhecido: {meta['tipo']}")

    def prever_matriz(self, X: np.ndarray) -> np.ndarray:
        if self.meta["tipo"] == "xgboost":
            return self.modelo.predict(X).astype(np.float64)
        import torch
        media, dp = self.meta["alvo_media"], self.meta["alvo_dp"]
        saidas = []
        with torch.no_grad():
            for i in range(0, len(X), 8192):
                xb = torch.as_tensor(X[i:i + 8192], dtype=torch.float32, device=self.dispositivo)
                saidas.append(self.modelo.rede(xb).squeeze(1).float().cpu().numpy())
        return np.concatenate(saidas) * dp + media

    def prever(self, smiles_lista: Sequence[str]) -> List[Optional[float]]:
        """Uma previsão por SMILES; None para SMILES inválido."""
        X, idx = featurizar_smiles(smiles_lista)
        saida: List[Optional[float]] = [None] * len(smiles_lista)
        if len(idx):
            for i, v in zip(idx, self.prever_matriz(X)):
                saida[i] = float(v)
        return saida

    def afinidade_de_smiles(self, smiles: str) -> Optional[float]:
        """Interface usada pela recompensa do RL (com cache: o RL repete moléculas)."""
        if smiles in self._cache:
            return self._cache[smiles]
        v = self.prever([smiles])[0]
        if len(self._cache) < 200_000:
            self._cache[smiles] = v
        return v


# ---------------------------------------------------------------------------
# Uso pela plataforma (interface web): só com pedido explícito e enzima conferida
# ---------------------------------------------------------------------------
# Apelidos de cada receptor, gravados no meta.json do modelo (só metadado: a
# seleção na interface é por caixa de seleção, não por nome).
ALIASES_POR_RECEPTOR: Dict[str, List[str]] = {
    "5USF": ["tyrosyl-tRNA synthetase", "tyrosine-tRNA ligase", "tirosil-tRNA sintetase",
             "TyrRS", "TyrRS Leishmania donovani", "5USF"],
    "2WUU": ["N-miristoiltransferase", "N-myristoyltransferase", "NMT",
             "NMT Leishmania donovani", "2WUU"],
    "9N67": ["PDB 9N67", "9N67", "DHODH L. braziliensis", "dihydroorotate dehydrogenase"],   # 3.71.0
    "4JZX": ["PDB 4JZX", "4JZX", "FPPS L. major", "farnesyl diphosphate synthase",
             "farnesyl pyrophosphate synthase", "farnesil difosfato sintase"],   # 3.91.0
}
ALIASES_PADRAO = ALIASES_POR_RECEPTOR["5USF"]  # compatibilidade com código antigo
_PASTA_SUBSTITUTO = "afinidade"      # dentro da pasta de modelos do gerador
_cache_substituto: Dict[str, Any] = {}


def _normalizar(txt: str) -> str:
    import re
    import unicodedata
    t = unicodedata.normalize("NFKD", txt or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "", t)


# Vários alvos (3.70.0): um substituto por receptor, cada um numa subpasta
# afinidade/<RECEPTOR>/. A pasta antiga (afinidade/meta.json, o modelo do 5USF
# instalado antes desta versão) continua sendo lida, identificada pelo receptor
# escrito no próprio meta.json.
RECEPTORES_SUPORTADOS: Dict[str, str] = {
    "5USF": "tyrosyl-tRNA synthetase (Leishmania donovani)",
    "2WUU": "N-miristoiltransferase (Leishmania donovani)",
    "9N67": "dihydroorotate dehydrogenase (Leishmania braziliensis)",   # 3.71.0: modelo treinado com 168.194 moléculas em docking Vina
    # 3.91.0: registrado para o treino local. O modelo só existe depois de rodar
    # tools/treinar_afinidade.py --receptor 4JZX --instalar; até lá a interface não o oferece.
    # Nome conforme o relatório de validação do RCSB ("Farnesyl pyrophosphate synthase", L. major).
    "4JZX": "farnesyl pyrophosphate synthase, FPPS (Leishmania major)",
}


def pasta_substituto(pasta_modelos, receptor: Optional[str] = None) -> Path:
    base = Path(pasta_modelos) / _PASTA_SUBSTITUTO
    return base / receptor if receptor else base


def _ler_meta(pasta: Path) -> Optional[Dict[str, Any]]:
    arq = pasta / "meta.json"
    if not arq.is_file():
        return None
    try:
        return json.loads(arq.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - meta corrompido deixa só aquele alvo indisponível
        return None


def modelos_instalados(pasta_modelos) -> Dict[str, Path]:
    """Receptor → pasta, de tudo que está instalado (inclui a pasta antiga, sem subpasta)."""
    base = pasta_substituto(pasta_modelos)
    achados: Dict[str, Path] = {}
    if not base.is_dir():
        return achados
    for sub in sorted(p for p in base.iterdir() if p.is_dir()):
        meta = _ler_meta(sub)
        if meta:
            achados[str(meta.get("receptor") or sub.name)] = sub
    legado = _ler_meta(base)
    if legado:
        achados.setdefault(str(legado.get("receptor") or "5USF"), base)
    return achados


def estado_substituto(pasta_modelos) -> Dict[str, Any]:
    """Resumo para a interface: quais alvos têm modelo instalado, e com que métricas."""
    modelos: Dict[str, Any] = {}
    for rec, pasta in modelos_instalados(pasta_modelos).items():
        meta = _ler_meta(pasta) or {}
        modelos[rec] = {
            "receptor": rec,
            "enzima": meta.get("alvo") or RECEPTORES_SUPORTADOS.get(rec, rec),
            "programa_docking": meta.get("programa_docking"),
            "unidade": meta.get("unidade"),
            "spearman_validacao": (meta.get("metricas_cv_arcabouco") or {}).get("spearman"),
            "moleculas_treino": meta.get("n_moleculas"),
            "versao_treino": meta.get("versao_treino"),
        }
    if not modelos:
        return {"disponivel": False, "modelos": {}, "receptores_suportados": RECEPTORES_SUPORTADOS,
                "como_instalar": "python tools/treinar_afinidade.py --receptor 2WUU --instalar"}
    return {"disponivel": True, "modelos": modelos, "receptores_suportados": RECEPTORES_SUPORTADOS,
            "natureza": "afinidade PREVISTA por substituto treinado em docking, não docking real"}


def carregar_substituto(pasta_modelos, receptor: str) -> "AfinidadePrevista":
    """Carrega (com cache por data de modificação) o substituto de UM receptor."""
    instalados = modelos_instalados(pasta_modelos)
    if receptor not in instalados:
        raise KeyError(receptor)
    pasta = instalados[receptor]
    marca = (pasta / "meta.json").stat().st_mtime
    chave = str(pasta)
    if chave not in _cache_substituto or _cache_substituto[chave][0] != marca:
        _cache_substituto[chave] = (marca, AfinidadePrevista.carregar(pasta, "cpu"))
    return _cache_substituto[chave][1]


class OraculoConjunto:
    """Junta os modelos marcados numa previsão só: a média das previsões de cada alvo.

    Decisão de projeto (3.70.0): a recompensa do RL recebe UM número por molécula.
    Com dois alvos marcados, usa-se a média aritmética, sem peso entre eles. Se
    algum modelo não prevê a molécula, a previsão conjunta é None e a recompensa
    ignora a afinidade daquela molécula (nunca preenche com outro valor).
    """

    def __init__(self, modelos: Dict[str, "AfinidadePrevista"]):
        self.modelos = modelos
        self._cache: Dict[str, Optional[float]] = {}

    def detalhar(self, smiles: str) -> Dict[str, Optional[float]]:
        """Previsão de cada alvo marcado, para mostrar separadamente na interface."""
        return {rec: m.afinidade_de_smiles(smiles) for rec, m in self.modelos.items()}

    def afinidade_de_smiles(self, smiles: str) -> Optional[float]:
        if smiles in self._cache:
            return self._cache[smiles]
        valores = list(self.detalhar(smiles).values())
        v = None if (not valores or any(x is None for x in valores)) else float(sum(valores) / len(valores))
        if len(self._cache) < 200_000:
            self._cache[smiles] = v
        return v
