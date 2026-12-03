"""Live-in-process smoke check for V5 neural-only API and static frontend."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from fastapi.testclient import TestClient
from backend.api.main import app


def main():
    with TestClient(app) as client:
        health = client.get("/health")
        info = client.get("/api/v1/model/info")
        page = client.get("/")
        js = client.get("/assets/app.js?v=5.0.0")
        assert health.status_code == 200, health.text
        assert info.status_code == 200, info.text
        assert page.status_code == 200 and "v5-experimental" in page.text
        assert js.status_code == 200 and "transformer-v5-experimental" in js.text
        model_info = info.json()
        assert model_info["transformer_v5_experimental_disponivel"], model_info
        assert model_info["transformer_v5_dispositivo"].startswith(("cuda", "cpu")), model_info
        request = {"tema": "Fantasia", "tipo": "Exploração", "dificuldade": "Médio", "seed": 7481206}
        first = client.post("/api/v1/missions/generate/transformer-v5-experimental", json=request)
        second = client.post("/api/v1/missions/generate/transformer-v5-experimental", json=request)
        assert first.status_code == second.status_code == 200, (first.text, second.text)
        one, two = first.json()["missoes"][0], second.json()["missoes"][0]
        assert one == two, "same request/seed did not reproduce identical output"
        assert one["metadados"]["fallback"] is False and one["metadados"]["fallbacks"] == "0"
        assert one["metadados"]["motor"] == "MiniGPT V5 experimental"
        print({"health": health.json(), "v5_available": model_info["transformer_v5_experimental_disponivel"],
               "frontend_http": page.status_code, "frontend_js_http": js.status_code,
               "seed_reproducible": True, "validation": one["validacao"],
               "fallback": one["metadados"]["fallback"], "sample": one})


if __name__ == "__main__":
    main()
