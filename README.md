# Churn Rate Prediction Example

Пример того, как можно запросто создать програмку для автоматизации предсказания Churn Rate из данных.

Зауск делается этапами.
1. Сначало переименовать файл `.example.env` на `.env`.
2. Потом загрузить все зависимости из `requirements.txt` используя `pip` или любой другой Python package manager.
3. Дальше запустить `python -m src.churn_rate_prediction.download` для скачивание данных.
4. Запустить `python -m src.churn_rate_prediction` для запуска построения логистической модели.
