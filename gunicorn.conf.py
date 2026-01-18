from entity_resolution.core.settings import Settings
settings = Settings()
wsgi_app = settings.asgi_application_factory
bind = "0.0.0.0:8100"
workers = 4
worker_class = "uvicorn.workers.UvicornWorker"
