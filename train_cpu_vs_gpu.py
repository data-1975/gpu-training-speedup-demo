# Importação das bibliotecas necessárias
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 🔹 Função para carregar os dados
def carregar_dados(file_path, frac_amostra=0.1):
    """Carrega os dados do arquivo e aplica amostragem se necessário."""
    if file_path.endswith('.parquet'):
        df = pd.read_parquet(file_path)
    elif file_path.endswith('.csv'):
        df = pd.read_csv(file_path, encoding='utf-8', low_memory=False)
    else:
        raise ValueError("Formato de arquivo não suportado. Use .csv ou .parquet")

    if 0 < frac_amostra < 1:
        df = df.sample(frac=frac_amostra, random_state=42)
   
    return df

# 🔹 Função para calcular métricas dos clientes
def calcular_metricas_clientes(df):
    """Calcula ticket médio, frequência de compra e quantidade total adquirida por cliente."""
    df_validos = df[df['quantidade'] > 0].copy()
    df_validos['ticket_medio'] = df_validos['valortotal'] / df_validos['quantidade']

    metricas_clientes = df_validos.groupby('idcliente').agg(
        ticket_medio=('ticket_medio', 'mean'),
        frequencia_compra=('dataconsumo', 'nunique'),
        quantidade_total=('quantidade', 'sum')
    ).reset_index()

    return metricas_clientes

# 🔹 Função para testar diferentes números de clusters e escolher o melhor
def encontrar_melhor_cluster(df_metricas, min_clusters=2, max_clusters=6):
    """Testa diferentes números de clusters e escolhe o melhor com base no Coeficiente de Silhueta."""
    scaler = StandardScaler()
    df_scaled = scaler.fit_transform(df_metricas[['ticket_medio', 'frequencia_compra', 'quantidade_total']])

    melhor_score = -1
    melhor_k = None
    resultados = []

    for k in range(min_clusters, max_clusters+1):
        if k >= len(df_scaled):  # Evita erro quando há menos clientes do que clusters
            continue
       
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(df_scaled)

        try:
            score = silhouette_score(df_scaled, labels)
            resultados.append((k, score))
        except ValueError:
            print(f"❌ Erro ao calcular o coeficiente de silhueta para k={k}. Pulando...")
            continue  # Pula para o próximo valor de k

        if score > melhor_score:
            melhor_score = score
            melhor_k = k

    if melhor_k is None:
        melhor_k = min_clusters  # Se nenhum k foi válido, assume o mínimo possível

    return melhor_k, resultados

# 🔹 Função para aplicar K-Means na segmentação com o melhor número de clusters
def segmentar_clientes(df_metricas, n_clusters):
    """Segmenta clientes usando K-Means baseado em ticket médio, frequência de compra e quantidade."""
    scaler = StandardScaler()
    df_scaled = scaler.fit_transform(df_metricas[['ticket_medio', 'frequencia_compra', 'quantidade_total']])

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df_metricas['Cluster'] = kmeans.fit_predict(df_scaled)

    return df_metricas, kmeans

# 🔹 Caminho para o arquivo
file_path = r'C:\Users\ander\OneDrive\Documentos\Base de Estudo\amostra_extraida.csv'

# 🔹 Carregar dados com amostragem
df = carregar_dados(file_path, frac_amostra=0.1)

# 🔹 Calcular métricas dos clientes
metricas_clientes = calcular_metricas_clientes(df)

# 🔹 Encontrar o melhor número de clusters
melhor_k, resultados_clusters = encontrar_melhor_cluster(metricas_clientes)

print(f"\n📊 Melhor número de clusters encontrado: {melhor_k}")

# 🔹 Aplicar segmentação com o melhor número de clusters
metricas_segmentadas, modelo_kmeans = segmentar_clientes(metricas_clientes, melhor_k)

# 🔹 Analisar diferenças entre os clusters
metricas_por_cluster = metricas_segmentadas.groupby('Cluster').agg(
    ticket_medio=('ticket_medio', 'mean'),
    frequencia_compra=('frequencia_compra', 'mean'),
    quantidade_total=('quantidade_total', 'mean')
)

print("\nMétricas por Cluster Refinado:")
print(metricas_por_cluster)

# 🔹 Gráficos para análise de clusters
plt.figure(figsize=(10, 5))

# Gráfico do número de clusters vs. Coeficiente de Silhueta
plt.subplot(1, 2, 1)
sns.lineplot(x=[x[0] for x in resultados_clusters], y=[x[1] for x in resultados_clusters], marker='o')
plt.title("Coeficiente de Silhueta por Número de Clusters")
plt.xlabel("Número de Clusters")
plt.ylabel("Coeficiente de Silhueta")

# Distribuição de clientes por cluster
plt.subplot(1, 2, 2)
sns.countplot(x=metricas_segmentadas['Cluster'])
plt.title("Distribuição de Clientes por Cluster")
plt.xlabel("Cluster")
plt.ylabel("Número de Clientes")

plt.tight_layout()
plt.show()

# 🔹 Salvar resultados refinados
metricas_por_cluster.to_csv("metricas_por_cluster_refinado.csv")
metricas_segmentadas.to_csv("clientes_segmentados_metricas_refinado.csv", index=True)

print("\nAnálises refinadas salvas como arquivos CSV.")
