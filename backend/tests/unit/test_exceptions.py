from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.exceptions import NotFoundError, register_exception_handlers
from app.core.middleware import RequestContextMiddleware


def build_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(app)

    @app.get("/missing")
    def missing():
        raise NotFoundError("nothing here")

    @app.get("/boom")
    def boom():
        raise RuntimeError("secret stack")

    return app


def test_not_found_shape_and_header():
    client = TestClient(build_app())
    response = client.get("/missing")
    assert response.status_code == 404
    body = response.json()
    assert body["error"]["code"] == "NOT_FOUND"
    assert body["error"]["message"] == "nothing here"
    assert body["error"]["request_id"]
    assert response.headers["X-Request-ID"] == body["error"]["request_id"]


def test_validation_error_is_unified():
    from fastapi import Query

    app = build_app()

    @app.get("/need")
    def need(value: int = Query(...)):
        return {"value": value}

    client = TestClient(app)
    response = client.get("/need")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


def test_internal_error_hides_stack():
    client = TestClient(build_app(), raise_server_exceptions=False)
    response = client.get("/boom")
    assert response.status_code == 500
    body = response.json()
    assert body["error"]["code"] == "INTERNAL"
    assert "secret stack" not in response.text
