# %%[markdown]
# # Informações importantes
# métrica de uso -> Erro médio quadrado
# %%[markdown]
# # Preparando o ambiente
# %%
from pathlib import Path
import random
# %%
ROOT = Path(__file__).resolve().parent.parent
# %%[markdown]
# # Importação dos dados
# %%
train_path = ROOT / "data/train_energy_data.csv"
test_path = ROOT / "data/test_energy_data.csv"
from numpy import mean
import pandas as pd
train_df = pd.read_csv(train_path, header=0)
test_df = pd.read_csv(test_path, header=0)
# %%[markdown]
# # Conhecendo os dados
# %%
train_df.head()
# %%
train_df.info()
# %%
train_df.describe()
# %%
import matplotlib.pyplot as plt
# %%
train_df.hist(bins=50, figsize=(12,10))
# %%
from pandas.plotting import scatter_matrix
train_num = train_df.select_dtypes(include=(float, int))
scatter_matrix(train_num, figsize=(12,10))
plt.show()
# %%
building_type_labels = train_df["Building Type"].unique()
building_type_values = train_df["Building Type"].value_counts().unique()
# %%
building_bar = plt.bar(x=building_type_labels, height=building_type_values)
plt.bar_label(building_bar, padding=3)
plt.show()
# %%
building_energy_mean = train_df.groupby("Building Type")["Energy Consumption"].mean()
print(type(building_energy_mean))
building_mean_values = building_energy_mean.values
print(type(building_type_values))
# %%
building_mean_bar = plt.bar(x=building_type_labels, height=building_mean_values)
plt.bar_label(building_mean_bar, padding=3)
plt.show()
# %%
train_num.corr()
# %%[markdown]
# Existem valores de correlação muito forte entre Consumo de Energia e Metragem  
#  
# E outras fracas entre Consumo de energia e número de habitantes e aparelhos usados.
#   
# Diagnóstico inicial: Treinar 2 modelos de ML com regressão linear, um com os atributos fracos e outro sem
# %%[markdown]
# # Testando combinações entre os atributos
# %%
train_df["occupant_per_square"] = train_df["Square Footage"] / train_df["Number of Occupants"]
train_df["appliance_per_square"] = train_df["Square Footage"] / train_df["Appliances Used"]
# %%
train_df.head(5)
# %%
# Verificando a correlação com as novas variáveis
train_num = train_df.select_dtypes(include=(float, int))
print(train_num.columns)
# %%
scatter_matrix(train_num, figsize=(20,12))
# %%[markdown]
# Bem, aparentemente as combinações não renderam nenhum fruto portanto podem ser retiradas
# %%
train_df.drop("occupant_per_square", inplace=True, axis=1)
train_df.drop("appliance_per_square", inplace=True, axis=1)
train_df.head(5)
# %%[markdown]
# Preparação dos dados para algoritmos de ML
# %%
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
# %%
preprocessing = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore", drop="first"), ["Building Type", "Day of Week"])
    ],
        remainder="passthrough",
        verbose_feature_names_out=False
)
preprocessing.set_output(transform="pandas")
# %%[markdown]
# # Criação Pipeline V1
# * Pipeline para o modelo de regressão Linear para base bruta, somente com a transformação
#       OneHotEncoder
# %%
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
#%%
lin_reg = make_pipeline(
    preprocessing, LinearRegression()
)
from sklearn.base import clone
lin_reg_v1 = clone(lin_reg)
lin_reg_v2 = clone(lin_reg)
# %%[markdown]
# # Treino e validação com conjunto de treinamento.
# %%
# Separando os alvos dos preditores 
train_label = train_df["Energy Consumption"].copy()
train_df = train_df.drop("Energy Consumption", axis=1)
# %%[markdown]
# # Treinamento do modelo 
# ## Modelo N1
# Esse modelo recebe todas as colunas da base de dados de treinamento
# %%
model_lin_reg_n1 = lin_reg_v1.fit(train_df, train_label)
# %%
train_prediction_n1 = model_lin_reg_n1.predict(train_df)
# %%
print(f"Valores previstos \n{train_prediction_n1[:5].round(2)}")
print(f"Valores originais \n{train_label[:5].values}")
# %%[markdown]
# # Treinamento do modelo
# %%[markdown]  
# # Avaliação do modelo N1
# %%
from sklearn.metrics import mean_squared_error
# %%
lin_mse = mean_squared_error(train_label, train_prediction_n1)
# %%
print(f"Erro médio quadrático {lin_mse}")
# %%[markdown]
# ## Modelo n2 
# Para esse modelo será retirada a coluna Average Temperature.
# %%
train_df_2 = train_df.drop("Average Temperature", axis=1)
# %%
train_df_2.head()
# %%
model_lin_reg_n2 = lin_reg_v2.fit(train_df_2, train_label)
# %%
train_prediction_n2 = model_lin_reg_n2.predict(train_df_2)
# %%
print(f"Valores previstos \n{train_prediction_n2[:5].round(2)}")
print(f"Valores originais \n{train_label.iloc[:5].values}")
# %%[markdown]
# ## Avaliação modelo N2
# %%
lin_2_mse = mean_squared_error(train_label, train_prediction_n2)
# %%
print(f"Erro médio quadrático {lin_2_mse}")
# %%[markdown]
# # Testando os modelos com dados de teste
# %%
test_df.head()
# %%
test = test_df.drop("Energy Consumption", axis=1)
test_label = test_df["Energy Consumption"].copy() 
# %%
#Modelo 1
# %%
test_prediction_n1 = model_lin_reg_n1.predict(test)
# %%[markdown]
# # Modelo 2
# %%
test_n2 = test.drop("Average Temperature", axis = 1)
# %%
test_prediction_n2 = model_lin_reg_n2.predict(test_n2)
# %%[markdown]
# # Avaliação dos modelos em testes
# %%
print(f"Valor previsto no modelo 1: \n{test_prediction_n1[:5].round(2)}")
print(f"Valor original: \n{test_label.iloc[:5].values.round(2)}")
test_results = mean_squared_error(test_label, test_prediction_n1)
print(f"Resultado do modelo de regressão linear número 1 {test_results}")
# %%
print(f"Valor previsto no modelo 2: \n{test_prediction_n2[:5].round(2)}")
print(f"Valor original: \n{test_label.iloc[:5].values.round(2)}")
test_results_2 = mean_squared_error(test_label, test_prediction_n2)
print(f"Resultados do modelo de regressão linear número 2 {test_results_2}")
# %%[markdown]
# # Modelo Decision Tree
# %%
from sklearn.tree import DecisionTreeRegressor
# %%
dec_tree = make_pipeline(
    preprocessing, DecisionTreeRegressor(random_state=42, max_depth=14)
)
dec_tree_1 = clone(dec_tree)
dec_tree_2 = clone(dec_tree)
# %%[markdown]
# # Treino do Decision Tree com modelo de base 1
# %%
model_dec_tree_1 = dec_tree_1.fit(train_df, train_label)
# %%
model_dec_tree_1_prediction = model_dec_tree_1.predict(train_df)
# %%
print(f"Dados originais: \n{train_label[:5].values}")
print(f"Dados previstos: \n{model_dec_tree_1_prediction[:5].round(2)}")
# %%
lin_mse_dec_tree = mean_squared_error(train_label, model_dec_tree_1_prediction)
print(f"Erro medio quadratico: {lin_mse_dec_tree}")
# %%[markdown]
# # Treino de Decision Tree com modelo de base 2
# %%
model_dec_tree_2 = dec_tree_2.fit(train_df_2, train_label)
model_dec_tree_2_prediction = model_dec_tree_2.predict(train_df_2)
# %%
print(f"Dados originais: \n{train_label.iloc[:5].values}")
print(f"Dados previstos: \n{model_dec_tree_2_prediction[:5]}")
# %%
mse_dec_tree_2 = mean_squared_error(train_label, model_dec_tree_2_prediction)
print(f"Erro medio quadratico: {mse_dec_tree_2}")
# %%[markdown]
# # Validacao com conjunto de teste
# ## Modelo de arvore de decisao 1
# %%
model_dec_tree_1_test_prediction = model_dec_tree_1.predict(test)
print(f"Dados originais {test_label.iloc[:5].values}")
print(f"Dados previstos {model_dec_tree_1_test_prediction[:5]}")
mse_dec_tree_1_test = mean_squared_error(test_label, model_dec_tree_1_test_prediction)
print(f"Erro medio quadratico \n{mse_dec_tree_1_test}")
# %%
model_dec_tree_2_test_prediction = model_dec_tree_2.predict(test_n2)
print(f"Dados originais {test_label.iloc[:5].values}")
print(f"Dados previsto {model_dec_tree_2_test_prediction[:5]}")
mse_dec_tree_2_test = mean_squared_error(test_label, model_dec_tree_2_test_prediction)
print(f"Erro medio quadratico {mse_dec_tree_2_test}")
# %%
