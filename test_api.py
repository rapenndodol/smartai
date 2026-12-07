"""
test_api.py
===========
Uji coba cepat endpoint FastAPI menggunakan TestClient (tanpa menjalankan server).

Menguji:
- GET /health
- GET / (dashboard HTML) dan GET /dashboard
- GET /latest sebelum ada data (status "waiting")
- POST /predict untuk tiga kondisi + format JSON
- GET /latest setelah ada data (data terbaru + history 20 data terakhir)

Jalankan:
    python test_api.py
"""

import re

from fastapi.testclient import TestClient

from app import app

SCENARIOS = [
    (
        "Nyaman",
        {"temperature": 24.0, "humidity": 50.0, "air_quality_ppm": 150},
        "GREEN",
        False,
    ),
    (
        "Kurang Nyaman",
        {"temperature": 27.0, "humidity": 60.0, "air_quality_ppm": 450},
        "YELLOW",
        False,
    ),
    (
        "Buruk",
        {"temperature": 34.0, "humidity": 70.0, "air_quality_ppm": 850},
        "RED",
        True,
    ),
]


def main() -> None:
    with TestClient(app) as client:
        # ---------------------------------------------------------------- #
        # Dashboard HTML
        # ---------------------------------------------------------------- #
        dashboard = client.get("/")
        assert dashboard.status_code == 200, dashboard.text
        assert "text/html" in dashboard.headers["content-type"]
        assert "Smart Environment Dashboard" in dashboard.text
        assert "/latest" in dashboard.text
        print("[DASHBOARD] GET / -> HTML dashboard OK")

        dashboard_alias = client.get("/dashboard")
        assert dashboard_alias.status_code == 200, dashboard_alias.text
        print("[DASHBOARD] GET /dashboard -> HTML dashboard OK")

        # ---------------------------------------------------------------- #
        # Health & waiting state
        # ---------------------------------------------------------------- #
        health = client.get("/health")
        assert health.status_code == 200, health.text
        health_data = health.json()
        assert health_data["status"] == "ok"
        assert health_data["model_loaded"] is True
        assert health_data["history_limit"] == 20
        print("[HEALTH]", health_data)

        waiting = client.get("/latest")
        assert waiting.status_code == 200, waiting.text
        waiting_data = waiting.json()
        assert waiting_data["status"] == "waiting", waiting_data
        assert waiting_data["data"] is None
        assert waiting_data["history"] == []
        print("[LATEST] Sebelum data masuk -> status 'waiting' OK")

        # ---------------------------------------------------------------- #
        # Tiga skenario prediksi
        # ---------------------------------------------------------------- #
        passed = 0
        for expected_condition, payload, expected_led, expected_buzzer in SCENARIOS:
            response = client.post("/predict", json=payload)
            assert response.status_code == 200, response.text
            data = response.json()

            assert data["condition"] == expected_condition, data
            assert data["led_status"] == expected_led, data
            assert data["buzzer"] is expected_buzzer, data
            assert isinstance(data["confidence"], (int, float)), data
            assert 0 <= data["confidence"] <= 100, data
            assert data["recommendation"].strip() != "", data

            passed += 1
            print(f"\n[PREDICT] Input    : {payload}")
            print(f"          Expected : {expected_condition}")
            print(f"          Response : {data}")

        # ---------------------------------------------------------------- #
        # Latest + history
        # ---------------------------------------------------------------- #
        latest = client.get("/latest")
        assert latest.status_code == 200, latest.text
        latest_data = latest.json()
        assert latest_data["status"] == "ok", latest_data
        assert latest_data["data"]["condition"] == "Buruk", latest_data
        assert len(latest_data["history"]) == len(SCENARIOS), latest_data
        assert latest_data["history"][-1]["condition"] == "Buruk"
        assert all(
            re.fullmatch(r"\d{2}:\d{2}:\d{2}", item["timestamp"])
            for item in latest_data["history"]
        ), latest_data["history"]
        print(f"\n[LATEST] {latest_data}")

        # ---------------------------------------------------------------- #
        # Batas riwayat maksimal 20 data
        # ---------------------------------------------------------------- #
        for index in range(25):
            response = client.post(
                "/predict",
                json={
                    "temperature": 34.0,
                    "humidity": 70.0,
                    "air_quality_ppm": 850,
                },
            )
            assert response.status_code == 200, response.text

        capped = client.get("/latest").json()
        assert capped["status"] == "ok"
        assert len(capped["history"]) == 20, len(capped["history"])
        assert capped["history"][-1]["condition"] == "Buruk"
        print("[HISTORY] 25 prediksi tambahan -> riwayat dibatasi 20 data OK")

        print(f"\n[OK] {passed}/{len(SCENARIOS)} skenario prediksi valid.")


if __name__ == "__main__":
    main()
