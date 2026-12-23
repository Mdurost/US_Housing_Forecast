"""FastAPI service: serves forecasts and controls the Airflow pipeline."""


def create_app(*args, **kwargs):
    # Imported on use, so the store can be used without the web dependencies.
    from housing_forecast.api.app import create_app as build

    return build(*args, **kwargs)


__all__ = ["create_app"]
