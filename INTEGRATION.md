# GeoCrop - integrating the trained models (end to end)

This guide takes the two trained GeoCrop models and wires them into the GeoCrop Django web app (`geocrop/`, the
folder with `manage.py`). The crop-type model is the `croptype_model.zip` in the root of this repository.

```
77-band composite GeoTIFF  ->  cropland model  ->  cropland.tif (probability)
                           ->  crop-type model (gate: probability >= 0.35)  ->  crop_type.tif
                           ->  coloured map (Leaflet overlay) + crop area table on the results page
```

| Model | Package | Where to get it | Size |
|---|---|---|---|
| Cropland (LSTM-64 weighted) | `cropland_model/` | `cropland_model.zip` from the project owner (FYP folder `Cropland_Croptype/1_Cropland/Final_Test/`) | 0.1 MB |
| Crop type (InceptionTime, 34 classes) | `croptype_model/` | `croptype_model.zip` in https://github.com/saneedkhani/CroptypeModel | 1.2 MB |

Both packages run on **CPU** (no GPU needed). Accuracy to expect: about 85 % overall accuracy (0.69 macro F1) on new
fields in the 8 training regions, about 60 % in a region the models have never seen.

---

## 1. Put the models into the project

Run from the `geocrop/` folder (the one with `manage.py`), in PowerShell:

```powershell
New-Item -ItemType Directory -Force ml_models
```

```powershell
Expand-Archive ..\Cropland_Croptype\1_Cropland\Final_Test\cropland_model.zip -DestinationPath ml_models -Force
```

```powershell
Invoke-WebRequest https://github.com/saneedkhani/CroptypeModel/raw/main/croptype_model.zip -OutFile ml_models\croptype_model.zip
```

```powershell
Expand-Archive ml_models\croptype_model.zip -DestinationPath ml_models -Force; Remove-Item ml_models\croptype_model.zip
```

Result:

```
geocrop/
|-- manage.py
|-- ml_models/
|   |-- cropland_model/   predict_cropland.py, geocrop_model.py, build_composite_stac.py, model/model.pt, model_card.json
|   `-- croptype_model/   predict_croptype.py, croptype_model.py, croptype_src/, model/model_frozen.pt,
|                         model/model_export.pt, model/classes.json, model_card.json
`-- frontend/
```

Both packages are small, so `ml_models/` can be committed with the app (needed for Render, which builds from git).
If `cropland_model.zip` unpacks without a top folder, move its files into `ml_models/cropland_model/`.

## 2. Install the Python packages

Add to `geocrop/requirements.txt` (keep the existing lines):

```
numpy
rasterio
Pillow
--extra-index-url https://download.pytorch.org/whl/cpu
torch
pystac-client
```

* `torch` from the CPU index is about 200 MB instead of 2 GB (no CUDA). Both models need it.
* `pystac-client` is only needed if the app builds composites itself (step 3, option B).

```powershell
pip install -r requirements.txt
```

## 3. The input: a 77-band composite GeoTIFF

The models do **not** take an ordinary RGB or single-date satellite image. They need one GeoTIFF with:

| Property | Value |
|---|---|
| Bands | 77 = 7 months (April ... October) x 11 values (B02 B03 B04 B05 B06 B07 B08 B8A B11 B12 NDVI), month by month |
| Values | int16 = reflectance x 10000 (NDVI x 10000), nodata -32768 |
| Pixels | monthly median of cloud-masked Sentinel-2 L2A, 30 m grid, CRS with a geotransform |
| Valid data | at least 6 of the 7 months per pixel (missing months are interpolated, the rest becomes no data) |

Two ways to get it:

* **A - the user uploads it.** For the 8 study areas the dataset already has them (`aoiN_composite_2022.tif` in the
  Kaggle dataset `archive/`). Check `src.count == 77` on upload and reject anything else with a clear message.
* **B - the app builds it** from free Sentinel-2 data for a bounding box (takes minutes; downloads from the internet):

```powershell
python ml_models\cropland_model\build_composite_stac.py --bbox -94.60 42.70 -94.55 42.74 --year 2022 --out composite.tif
```

## 4. Test the two models by hand (before touching Django)

Run the cropland model (output band 1 = cropland probability):

```powershell
python ml_models\cropland_model\predict_cropland.py --composite composite.tif --model-dir ml_models\cropland_model\model --out cropland.tif
```

Run the crop-type model on the same composite:

```powershell
python ml_models\croptype_model\predict_croptype.py --composite composite.tif --cropland cropland.tif --out crop_type.tif
```

Outputs:

| File | Band | Meaning |
|---|---|---|
| `cropland.tif` | 1 | cropland probability 0-1 (nodata -1) |
| | 2 | class with a 0.5 threshold (1 crop, 0 non-crop, 255 no data) - **do not use in the app** |
| `crop_type.tif` | 1 | CDL crop code; **0 = not cropland / no data**, 9999 = other crops (names in `model/classes.json`) |
| | 2 | confidence of the crop type 0-1 (-1 none) |
| | 3 | the cropland probability used by the gate |

Use `crop_type.tif` band 1 as the single source of truth. The crop-type gate is 0.35, while band 2 of `cropland.tif`
uses 0.5, so the two disagree for pixels with a probability between 0.35 and 0.5.

Speed on a 4-core laptop: about 650,000 pixels (an 800 x 800 px area) in 11 s (cropland) + 95 s (crop type).

## 5. Add the pipeline module

Create `frontend/crop_pipeline.py`:

```python
"""Runs the cropland + crop-type models on a 77-band composite and renders the result for the map."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import rasterio

from . import analysis

BASE_DIR = Path(__file__).resolve().parent.parent          # geocrop/
CROPLAND_DIR = BASE_DIR / "ml_models" / "cropland_model"
CROPTYPE_DIR = BASE_DIR / "ml_models" / "croptype_model"
N_BANDS = 77

# Approximate CDL colours; crops not listed are drawn grey.
CROP_COLOURS = {
    1: (255, 211, 0), 5: (38, 112, 0), 24: (168, 112, 0), 23: (216, 181, 107), 22: (137, 98, 0),
    2: (255, 38, 38), 3: (0, 168, 228), 31: (209, 255, 0), 36: (255, 168, 227), 37: (165, 245, 141),
    61: (191, 191, 122), 21: (226, 0, 124), 28: (160, 89, 137), 27: (172, 0, 124), 6: (255, 255, 0),
    12: (221, 165, 11), 42: (168, 0, 0), 43: (112, 38, 0), 53: (84, 255, 0), 75: (0, 168, 132),
    204: (0, 255, 140), 54: (255, 102, 102), 68: (186, 0, 79), 69: (112, 68, 137), 10: (112, 165, 0),
    9999: (150, 150, 150),
}


class PipelineError(Exception):
    """A problem the user should see as a plain message."""


def class_names():
    c = json.loads((CROPTYPE_DIR / "model" / "classes.json").read_text())
    return dict(zip(c["index_to_cdl_code"], c["index_to_name"]))


def _run(script, args, cwd):
    # Each package runs in its own process: a model is loaded per run and memory is freed afterwards.
    r = subprocess.run([sys.executable, str(cwd / script), *map(str, args)], cwd=cwd,
                       capture_output=True, text=True, timeout=3600)
    if r.returncode != 0:
        raise PipelineError(f"{script} failed: {r.stderr.strip()[-1500:]}")
    return r.stdout


def check_composite(path):
    with rasterio.open(path) as src:
        if src.count != N_BANDS:
            raise PipelineError(f"The file has {src.count} bands; the models need a {N_BANDS}-band monthly composite "
                                "(7 months x 11 Sentinel-2 values, April-October).")
        if src.crs is None:
            raise PipelineError("The composite has no coordinate system (CRS).")


def colour_map(crop_type_path, out_path):
    """Writes band 1 of crop_type.tif as a 1-band uint16 GeoTIFF with an embedded colour table,
    which analysis.process_tif_to_png already renders in class colours (0 = transparent)."""
    with rasterio.open(crop_type_path) as src:
        codes = src.read(1)
        prof = src.profile.copy()
    codes = np.where(codes > 0, codes, 0).astype(np.uint16)
    prof.update(count=1, dtype="uint16", nodata=0, compress="deflate")
    prof.pop("predictor", None)
    with rasterio.open(out_path, "w", **prof) as dst:
        dst.write(codes, 1)
        dst.write_colormap(1, {code: rgb + (255,) for code, rgb in CROP_COLOURS.items()})
    return out_path


def crop_summary(crop_type_path):
    """Pixels and hectares per crop (the grid must be in metres, as the composites are)."""
    names = class_names()
    with rasterio.open(crop_type_path) as src:
        codes = src.read(1)
        px_ha = float(abs(src.transform.a * src.transform.e)) / 10_000
    valid = codes > 0
    values, counts = np.unique(codes[valid].astype(int), return_counts=True)
    rows = [{"code": int(v), "crop": names.get(int(v), str(v)), "pixels": int(n), "hectares": round(n * px_ha, 1)}
            for v, n in zip(values, counts)]
    rows.sort(key=lambda r: -r["pixels"])
    total = int(valid.sum())
    for r in rows:
        r["share"] = round(100 * r["pixels"] / total, 1) if total else 0.0
    return {"crops": rows, "cropland_pixels": total, "cropland_hectares": round(total * px_ha, 1)}


def run(composite_path, out_dir):
    """composite -> cropland.tif -> crop_type.tif -> crop_type_colour.tif + preview.png + summary.json"""
    composite_path, out_dir = Path(composite_path).resolve(), Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    check_composite(composite_path)
    cropland, crop_type = out_dir / "cropland.tif", out_dir / "crop_type.tif"

    _run("predict_cropland.py", ["--composite", composite_path, "--model-dir", CROPLAND_DIR / "model",
                                 "--out", cropland], CROPLAND_DIR)
    _run("predict_croptype.py", ["--composite", composite_path, "--cropland", cropland,
                                 "--out", crop_type], CROPTYPE_DIR)

    coloured = colour_map(crop_type, out_dir / "crop_type_colour.tif")
    info = analysis.process_tif_to_png(coloured, out_dir / "preview.png")
    summary = crop_summary(crop_type)
    summary["bounds"] = info["bounds"]
    summary["model_card"] = json.loads((CROPTYPE_DIR / "model_card.json").read_text())   # traceability
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary
```

## 6. Run it in the background and add the views

The prediction takes one to several minutes, longer than a web request may last (gunicorn's default timeout is 30 s).
Start it in a background thread, and let the page poll its status. Add to `frontend/views.py`:

```python
import threading
from . import crop_pipeline

def _predict_job(upload_id, composite_path):
    out = analysis.upload_dir(upload_id)
    status = out / "status.json"
    status.write_text(json.dumps({"state": "running"}))
    try:
        crop_pipeline.run(composite_path, out)
        status.write_text(json.dumps({"state": "done"}))
    except Exception as e:                       # PipelineError or anything unexpected
        status.write_text(json.dumps({"state": "error", "error": str(e)}))

def predict_upload_view(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST required."}, status=405)
    f = request.FILES.get("composite")
    if f is None:
        return JsonResponse({"error": "Choose a 77-band composite .tif file."}, status=400)
    try:
        analysis.validate_extension(f.name)
        upload_id = analysis.new_upload_id()
        path = analysis.save_uploaded_tif(f, upload_id)
        crop_pipeline.check_composite(path)
    except (analysis.AnalysisUploadError, crop_pipeline.PipelineError) as e:
        return JsonResponse({"error": str(e)}, status=400)
    threading.Thread(target=_predict_job, args=(upload_id, path), daemon=True).start()
    return JsonResponse({"id": upload_id, "status_url": reverse("frontend:predict_status", args=[upload_id])})

def predict_status_view(request, upload_id):
    out = analysis.upload_dir(upload_id)
    status_file = out / "status.json"
    if not status_file.exists():
        raise Http404("Unknown job.")
    status = json.loads(status_file.read_text())
    if status["state"] == "done":
        status["summary"] = json.loads((out / "summary.json").read_text())
        status["preview_url"] = reverse("frontend:analysis_preview", args=[upload_id])
    return JsonResponse(status)
```

Add to `frontend/urls.py`:

```python
    path('predict/upload/', views.predict_upload_view, name='predict_upload'),
    path('predict/status/<str:upload_id>/', views.predict_status_view, name='predict_status'),
```

The existing `analysis_preview` view already serves `analysis_data/<id>/preview.png`, so the coloured map needs no
new view.

## 7. Show the result in the page

In the upload / processing template:

```html
<form id="predict-form" enctype="multipart/form-data">
  {% csrf_token %}
  <input type="file" name="composite" accept=".tif,.tiff" required>
  <button type="submit">Map crops</button>
</form>
<div id="predict-status"></div>
<table id="crop-table"></table>

<script>
document.getElementById("predict-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const status = document.getElementById("predict-status");
  status.textContent = "Uploading...";
  const r = await fetch("{% url 'frontend:predict_upload' %}", {method: "POST", body: new FormData(e.target)});
  const job = await r.json();
  if (!r.ok) { status.textContent = job.error; return; }
  status.textContent = "Running the cropland and crop-type models...";
  const timer = setInterval(async () => {
    const s = await (await fetch(job.status_url)).json();
    if (s.state === "running") return;
    clearInterval(timer);
    if (s.state === "error") { status.textContent = s.error; return; }
    status.textContent = `Done: ${s.summary.cropland_hectares} ha of cropland`;
    L.imageOverlay(s.preview_url, s.summary.bounds).addTo(map);          // your Leaflet map
    document.getElementById("crop-table").innerHTML =
      "<tr><th>Crop</th><th>Hectares</th><th>Share</th></tr>" +
      s.summary.crops.map(c => `<tr><td>${c.crop}</td><td>${c.hectares}</td><td>${c.share}%</td></tr>`).join("");
  }, 3000);
});
</script>
```

## 8. Check that it works

1. Start the app with `python manage.py runserver`.
2. Upload a known composite (for example `aoi5_composite_2022.tif` from the dataset).
3. Expected: the status changes to "Done" after about 2 minutes. The map shows mostly corn (yellow) and soybeans
   (green), pixels outside cropland are transparent, and the table lists Corn and Soybeans first.
4. `analysis_data/<id>/` contains `cropland.tif`, `crop_type.tif`, `crop_type_colour.tif`, `preview.png`,
   `summary.json` and `status.json`.

Reference result for area 5 (the end-to-end check of the two packages): 567,634 pixels got a crop type, 85,360 were
ignored by the gate, and 96.7 % of the labelled pixels were correct. That area was part of the training data, so
expect less elsewhere.

## 9. Deployment notes (Render)

* Commit `ml_models/` (1.3 MB in total) so the build has the models. `build.sh` already runs `pip install -r requirements.txt`.
* Keep the CPU-only torch index line in `requirements.txt`, or the build downloads CUDA (about 2 GB).
* Use a single gunicorn worker or a persistent disk: the background thread writes to `frontend/analysis_data/`,
  and the status poll must reach the same machine. For many users, move `_predict_job` to a task queue (Celery / RQ).
* Free instances have 512 MB of RAM. Both models process 256 rows at a time, so memory stays low, but very large
  composites take long. Limit the upload size (for example 2,000 x 2,000 px).

## 10. Troubleshooting

| Message | Cause | Fix |
|---|---|---|
| `... bands, expected 77` / "needs a 77-band monthly composite" | an RGB or single-date image was uploaded | build the composite (step 3) |
| `No module named torch` | torch not installed in the app environment | step 2 |
| everything is code 0 | the cropland model found no cropland, or fewer than 6 valid months per pixel (clouds) | check `cropland.tif` band 1; build the composite with `--max-cloud 50` |
| map placed in the wrong spot | composite without a proper CRS / geotransform | rebuild it with `build_composite_stac.py` |
| request times out | prediction run inside the request | use the background job (step 6) |

## Limits

Trained on 8 US areas for 2022 (April-October). Other countries, years or seasons are not validated. The models label
single 30 m pixels and have no field boundaries. Rare crops are often predicted as a common one; "Other crops" (9999)
merges 47 rare CDL classes.
