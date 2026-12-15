"""API and SQLite integration tests for PolypVision FastAPI backend."""

from __future__ import annotations

import asyncio
import io
import sys
from pathlib import Path

import httpx
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.main import app


def _make_png_bytes(width: int = 128, height: int = 96, is_mask: bool = False) -> bytes:
    if is_mask:
        arr = np.zeros((height, width), dtype=np.uint8)
        arr[20:70, 30:95] = 255
        img = Image.fromarray(arr, mode="L")
    else:
        arr = np.random.randint(20, 230, size=(height, width, 3), dtype=np.uint8)
        img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_fastapi_endpoints_and_prediction_pdf_flow():
    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Health & dataset
            r_health = await client.get("/api/health")
            assert r_health.status_code == 200
            assert r_health.json()["status"] == "ok"

            r_ds = await client.get("/api/dataset/info")
            assert r_ds.status_code == 200
            ds = r_ds.json()
            assert ds["valid"] is True
            assert ds["valid_pairs"] == 1000
            assert ds["splits"]["train"] == 700

            r_samples = await client.get("/api/dataset/samples?split=test&page=1&page_size=4")
            assert r_samples.status_code == 200
            assert len(r_samples.json()["items"]) == 4

            # 2. Checkpoints, single-model info & experiments
            r_ckpts = await client.get("/api/checkpoints")
            assert r_ckpts.status_code == 200
            ckpts = r_ckpts.json()["checkpoints"]
            assert len(ckpts) >= 1

            r_model = await client.get("/api/model/info")
            assert r_model.status_code == 200
            minfo = r_model.json()
            assert minfo["model_ready"] is True
            assert minfo["checkpoint_path"] == "models/best_model.pth"
            assert minfo["dataset"]["valid_pairs"] == 1000

            r_exps = await client.get("/api/experiments")
            assert r_exps.status_code == 200
            assert len(r_exps.json()["experiments"]) >= 1

            r_evals = await client.get("/api/evaluations")
            assert r_evals.status_code == 200
            evals = r_evals.json()["evaluations"]
            assert len(evals) >= 1

            r_csv = await client.get(evals[0]["csv_url"])
            assert r_csv.status_code == 200
            assert "dice,iou,precision" in r_csv.text

            # 3. Predict WITHOUT ground-truth mask -> metrics must be null
            img_bytes = _make_png_bytes(is_mask=False)
            r_pred_no_gt = await client.post(
                "/api/predict",
                files={"image": ("colon_test.png", img_bytes, "image/png")},
                data={"checkpoint_path": ckpts[0]["path"], "threshold": "0.5"},
            )
            assert r_pred_no_gt.status_code == 200
            p1 = r_pred_no_gt.json()
            assert p1["has_ground_truth"] is False
            assert p1["metrics"] is None
            assert "finding" in p1 and "status_label" in p1["finding"]
            assert len(p1["images"]["mask_png_b64"]) > 100
            assert len(p1["images"]["heatmap_pure_png_b64"]) > 100
            assert len(p1["images"]["boundary_png_b64"]) > 100

            for kind in ("normal", "polyp", "polyp_mask"):
                r_demo = await client.get(f"/api/demo-samples/{kind}")
                assert r_demo.status_code == 200
                assert len(r_demo.content) > 500

            # 4. Predict WITH ground-truth mask -> metrics calculated
            gt_bytes = _make_png_bytes(is_mask=True)
            r_pred_gt = await client.post(
                "/api/predict",
                files={
                    "image": ("colon_test.png", img_bytes, "image/png"),
                    "gt_mask": ("colon_mask.png", gt_bytes, "image/png"),
                },
                data={"checkpoint_path": ckpts[0]["path"], "threshold": "0.5"},
            )
            assert r_pred_gt.status_code == 200
            p2 = r_pred_gt.json()
            assert p2["has_ground_truth"] is True
            assert p2["metrics"] is not None
            assert 0.0 <= p2["metrics"]["dice"] <= 1.0
            assert len(p2["images"]["boundary_png_b64"]) > 100

            # 5. Export PDF report
            r_pdf = await client.post(
                "/api/report/pdf",
                json={
                    "analysis_id": p2["analysis_id"],
                    "overlay_alpha": 0.45,
                    "heatmap_alpha": 0.55,
                    "cmap_name": "turbo",
                },
            )
            assert r_pdf.status_code == 200
            assert r_pdf.headers["content-type"] == "application/pdf"
            assert r_pdf.content.startswith(b"%PDF")

            # 6. Saved analyses persistence, image/PDF endpoints, and cleanup delete
            r_list = await client.get("/api/analyses")
            assert r_list.status_code == 200
            saved_ids = {item["analysis_id"] for item in r_list.json()["analyses"]}
            assert p1["analysis_id"] in saved_ids
            assert p2["analysis_id"] in saved_ids

            for kind in ("original", "mask", "overlay", "heatmap", "boundary"):
                r_img = await client.get(f"/api/analyses/{p2['analysis_id']}/image/{kind}")
                assert r_img.status_code == 200
                assert r_img.headers["content-type"] == "image/png"

            r_saved_pdf = await client.get(f"/api/analyses/{p2['analysis_id']}/pdf")
            assert r_saved_pdf.status_code == 200
            assert r_saved_pdf.headers["content-type"] == "application/pdf"
            assert r_saved_pdf.content.startswith(b"%PDF")

            for aid in (p1["analysis_id"], p2["analysis_id"]):
                r_del = await client.delete(f"/api/analyses/{aid}")
                assert r_del.status_code == 200
                assert r_del.json()["deleted"] is True
                assert not (PROJECT_ROOT / "results" / "saved_analyses" / aid).exists()

    asyncio.run(_run())
