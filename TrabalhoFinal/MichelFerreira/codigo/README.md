# Predição de RUL — CPE727

Biblioteca Python 3.11 para preparação de dados, modelos e avaliação
de predições de vida útil remanescente no C-MAPSS.

## Módulos

- cpe727.preprocessing: leitura, padronização e janelas por motor.
- cpe727.evaluation: RMSE, MAE e score assimétrico da NASA.
- cpe727.models: XGBoost, autoencoder com regressor, CNN, LSTM e Transformer.

## Ambiente

Na pasta codigo, execute uv sync --locked para instalar as dependências.
Use uv sync --locked --extra experimentos para incluir XGBoost e Matplotlib.
O requirements.txt registra as versões do ambiente original e uv.lock fixa
a resolução do projeto.

## Importação

    from cpe727.preprocessing import load_cycles, fit_standardizer, make_windows
    from cpe727.evaluation import regression_metrics
    from cpe727.models import LSTMRegressor

O pacote disponibiliza funções e classes para importação. Os modelos
ainda precisam ser integrados aos experimentos de treinamento e validação.

## Structured results

make_windows returns a WindowedData instance with windows, targets, and
engine_ids. regression_metrics returns a RegressionMetrics instance with
rmse, mae, and score. The types are defined in their respective preprocessing.entities and evaluation.entities modules.
## Download dos dados

O notebook baixa o FD001 sob demanda se os três arquivos ainda não existirem.
Os arquivos temporários são removidos após o download. A imagem Docker não inclui
a pasta dados/. Para persistir os arquivos entre execuções, monte um volume:

    docker build -t cpe727-rul .
    docker run --rm -p 127.0.0.1:8888:8888 -v "$PWD/dados:/app/dados" -v "$PWD/resultados:/app/resultados" cpe727-rul

Abra o endereço com token exibido pelo JupyterLab. Também é possível baixar
os dados por importação Python:

    from cpe727.preprocessing import download_cmapss
    files = download_cmapss("dados", subset="FD001")

Fonte: [catálogo NASA](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data).
O download padrão usa uma [cópia pública no GitHub](https://github.com/SumantMalekar/CMAPSSData).
## Notebooks de treinamento

Execute as células do notebook de cada modelo no JupyterLab.

- notebooks/training_xgboost.ipynb
- notebooks/training_cnn.ipynb
- notebooks/training_lstm.ipynb
- notebooks/training_transformer.ipynb
- notebooks/training_autoencoder.ipynb

O notebook training_deep_learning.ipynb foi preservado como versão conjunta.
Para predição, use prediction.ipynb e selecione MODEL_NAME.

Cada treinamento salva o modelo e o resultado em resultados/. O arquivo
resultados/metrics.html é atualizado automaticamente ao salvar um resultado.
Ele reúne RMSE, MAE e score NASA por partição, hiperparâmetros, históricos
de perdas e previsões do teste. O relatório também inclui as tentativas
de tuning do XGBoost.

Para reconstruir o HTML a partir dos arquivos *_result.pkl:

    from cpe727.results import refresh_report
    refresh_report("resultados")

No Docker, monte resultados/ como volume para preservar os arquivos após
encerrar o contêiner. Uma nova execução do mesmo modelo substitui seus
arquivos anteriores. Os hiperparâmetros iniciais são escolhas configuráveis.
A validação utiliza janelas de motores separados do treino; o teste oficial
usa a última janela de cada motor.
