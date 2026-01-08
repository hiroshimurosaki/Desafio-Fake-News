import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
import api_key
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# --- Imports do LangChain e Pydantic ---
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from typing import List, Literal

# (1) Configuração e modelagem dos dados.

os.environ['OPENAI_API_KEY'] = api_key.api_key

#Definição do Schema
class RelatorioAnalise(BaseModel):
    """
    Estrutura do relatório de análise de veracidade de notícias.
    """
    classificacao_binaria: int = Field(
        ..., 
        description="0 para notícia VERDADEIRA, 1 para notícia FALSA/ENGANOSA/SÁTIRA"
    )
    
    tipo_desinformacao: Literal[
        "Noticia Verdadeira", 
        "Sátira ou Paródia", 
        "Falsa Conexão", 
        "Conteúdo Enganoso", 
        "Falso Contexto", 
        "Conteúdo Impostor", 
        "Conteúdo Manipulado", 
        "Conteúdo Fabricado"
    ] = Field(..., description="Categoria específica da notícia baseada no conteúdo.")
    
    justificativa: str = Field(
        ..., 
        description="Explicação detalhada do raciocínio para a classificação."
    )
    
    fatos_veridicos: List[str] = Field(
        default=[], 
        description="Lista de fatos citados no texto que são reais/confirmados."
    )
    
    fatos_falsos_ou_distorcidos: List[str] = Field(
        default=[], 
        description="Lista de afirmações no texto que são falsas, inventadas ou distorcidas."
    )

# (2) Preparação Dataset

print("Carregando dataset")

dataset = load_dataset("recogna-nlp/fakerecogna2-extrativa", split='train')
df = pd.DataFrame(dataset)

# Filtrando 50 Verdadeiras (0) e 50 Falsas (1)
df_true = df[df['Label'] == 0].head(50)
df_fake = df[df['Label'] == 1].head(50)

# Concatenando e embaralhando para o teste não ficar viciado
df_final = pd.concat([df_true, df_fake]).sample(frac=1, random_state=42).reset_index(drop=True)

print(f"Dataset pronto: {len(df_final)} notícias carregadas para análise.")

# (3) Construção do agente.

#Instância do modelo
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

#Structured Output
agente_analista = llm.with_structured_output(RelatorioAnalise)

#Prompt
system_prompt = """
Você é um Agente Especialista em Checagem de Fatos (Fact-Checking).
Sua missão é analisar notícias, identificar padrões de desinformação e gerar um relatório técnico.

Siga estas definições para o campo 'tipo_desinformacao':
- Sátira ou Paródia: Humor, não tem intenção de causar mal, mas pode enganar.
- Falsa Conexão: Manchetes, imagens ou legendas não confirmam o conteúdo.
- Conteúdo Enganoso: Uso enganoso de informações para incriminar alguém ou algo.
- Falso Contexto: Conteúdo genuíno é compartilhado com contexto falso.
- Conteúdo Impostor: Quando fontes genuínas são imitadas (ex: site falso fingindo ser G1).
- Conteúdo Manipulado: Informação ou imagem genuína manipulada para enganar (ex: photoshop).
- Conteúdo Fabricado: Conteúdo novo, totalmente falso.
- Noticia Verdadeira: Fatos apurados e corretos.

Se a 'classificacao_binaria' for 0, o tipo deve ser 'Noticia Verdadeira'.
"""

prompt_template = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "Analise a seguinte notícia e gere o relatório:\n\n{texto_noticia}")
])

# Chain

# Prompt -> Agente
chain = prompt_template | agente_analista

# (4) Loop

resultados = []

print("\nO Agente iniciou a análise das 100 notícias\n")

for index, row in df_final.iterrows():
    #Limite de 3500 caracteres para não gastar muito tempo em uma só notícia.
    texto = row['Noticia'][:3500]
    label_real = row['Label']
    

    resposta: RelatorioAnalise = chain.invoke({"texto_noticia": texto})
        
    resultados.append({
        "texto_original": texto[:100] + "...", # Guardar só o começo para referência
        "label_real": label_real,
        "label_pred": resposta.classificacao_binaria,
        "tipo_pred": resposta.tipo_desinformacao,
        "justificativa": resposta.justificativa,
        "topicos_verdadeiros": resposta.fatos_veridicos,
        "topicos_falsos": resposta.fatos_falsos_ou_distorcidos
    })
        
    # Feedback
    status = "ACERTOU" if label_real == resposta.classificacao_binaria else "ERROU"
    print(f"[{index+1}/100] Real: {label_real} | Pred: {resposta.classificacao_binaria} -> {status}")

# Criação do DataFrame de Resultados
df_res = pd.DataFrame(resultados)

# (5) Avaliação

print("\n" + "="*40)
print("RELATÓRIO DE DESEMPENHO")
print("="*40)

# Métricas Scikit-Learn
acc = accuracy_score(df_res['label_real'], df_res['label_pred'])
print(f"Acurácia Global: {acc:.2%}\n")

print("Relatório Detalhado:")
print(classification_report(df_res['label_real'], df_res['label_pred'], target_names=['Verdadeiro (0)', 'Falso (1)']))

# (6) Gráficos

# Configuração visual do Seaborn
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# --- Gráfico 1: Matriz de Confusão ---
cm = confusion_matrix(df_res['label_real'], df_res['label_pred'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Pred: Verdadeiro', 'Pred: Falso'],
            yticklabels=['Real: Verdadeiro', 'Real: Falso'])
axes[0].set_title("Matriz de Confusão")

# --- Gráfico 2: Tipos de Fake News Identificados ---

df_fakes_preditas = df_res[df_res['label_pred'] == 1]

if not df_fakes_preditas.empty:
    sns.countplot(y='tipo_pred', data=df_fakes_preditas, 
                  order=df_fakes_preditas['tipo_pred'].value_counts().index, 
                  palette='viridis', ax=axes[1])
    axes[1].set_title("Classificação dos Tipos de Desinformação")
    axes[1].set_xlabel("Quantidade")
    axes[1].set_ylabel("")
else:
    axes[1].text(0.5, 0.5, "Nenhuma Fake News Detectada", ha='center')

plt.tight_layout()
plt.show()

# (7) Avaliação Qualitativa
print("\n" + "="*40)
print("ANÁLISE QUALITATIVA")
print("="*40)

# 1 exemplo de Verdadeiro Corretamente Classificado
ex_true = df_res[(df_res['label_real'] == 0) & (df_res['label_pred'] == 0)].head(1)
if not ex_true.empty:
    r = ex_true.iloc[0]
    print(f"\n[Exemplo Correto - Verdadeiro]")
    print(f"Notícia: {r['texto_original']}")
    print(f"Justificativa do Agente: {r['justificativa']}")
    print(f"Fatos Verídicos Extraídos: {r['topicos_verdadeiros']}")

# 1 exemplo de Fake Corretamente Classificado
ex_fake = df_res[(df_res['label_real'] == 1) & (df_res['label_pred'] == 1)].head(1)
if not ex_fake.empty:
    r = ex_fake.iloc[0]
    print(f"\n[Exemplo Correto - Fake News ({r['tipo_pred']})]")
    print(f"Notícia: {r['texto_original']}")
    print(f"Justificativa do Agente: {r['justificativa']}")
    print(f"Fatos Falsos Identificados: {r['topicos_falsos']}")
