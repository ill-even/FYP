# Builds PAKGEO.exe and assembles PAKGEO_release\ -- the one folder to copy to the demo machine.
#
#   powershell -ExecutionPolicy Bypass -File build_exe.ps1             # build + assemble
#   powershell -ExecutionPolicy Bypass -File build_exe.ps1 -SkipBuild  # re-assemble from the last build
#
# PAKGEO_release\
#   PAKGEO\PAKGEO.exe        the app (+ _internal\ libraries)
#   PAKGEO\data\             satellite index + regional-style model
#   PAKGEO\models\           CLIP / SigLIP / PaddleOCR models (runs offline)
#   notebooks\               training notebooks, for the panel
#   HOW_TO_RUN.txt
param([switch]$SkipBuild)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".venv\Scripts\python.exe"
$rel = "PAKGEO_release"
$app = "$rel\PAKGEO"

if (-not $SkipBuild) {
    Write-Host "=== installing PyInstaller" -ForegroundColor Cyan
    & $py -m pip install -q pyinstaller
    Write-Host "=== building (10-30 min)" -ForegroundColor Cyan
    & $py -m PyInstaller --noconfirm --clean --distpath _build\dist --workpath _build\work packaging\PAKGEO.spec
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
}

Write-Host "=== assembling $rel" -ForegroundColor Cyan
if (Test-Path $app) { Remove-Item -Recurse -Force $app }
New-Item -ItemType Directory -Force $rel | Out-Null
Copy-Item -Recurse _build\dist\PAKGEO $app

New-Item -ItemType Directory -Force "$app\data\regional_style" | Out-Null
Copy-Item data\pakistan_sentinel2.faiss, data\pakistan_sentinel2_meta.parquet, data\pk_osm_pois.parquet, data\pak_adm1.geojson "$app\data\"
if (Test-Path data\pk_overture_places.parquet) {     # optional: built by tools/build_overture_places.py
    Copy-Item data\pk_overture_places.parquet "$app\data\"
} else { Write-Host "  (no data\pk_overture_places.parquet -- sign lookup uses OpenStreetMap only)" -ForegroundColor Yellow }
Copy-Item data\regional_style\regional_style_model.pt, data\regional_style\regional_style_config.json, data\regional_style\CREDITS.csv "$app\data\regional_style\"
if (Test-Path data\street_index\street_embeddings.npy) {      # optional: built by notebooks/03_street_retrieval_index.ipynb
    New-Item -ItemType Directory -Force "$app\data\street_index" | Out-Null
    Copy-Item data\street_index\street_embeddings.npy, data\street_index\street_meta.parquet "$app\data\street_index\"
} else { Write-Host "  (no data\street_index -- street-photo matching will be off)" -ForegroundColor Yellow }
if (Test-Path data\landmark_index\landmark_photo_embeddings.npy) {    # built by tools/build_landmark_index.py
    New-Item -ItemType Directory -Force "$app\data\landmark_index" | Out-Null
    Copy-Item data\landmark_index\* "$app\data\landmark_index\"
} else { Write-Host "  (no data\landmark_index -- landmark recognition will be off)" -ForegroundColor Yellow }
$placeOn = Test-Path data\place_index\megaloc_emb.npy           # built by tools/dense_place_index.py build
if ($placeOn) {
    New-Item -ItemType Directory -Force "$app\data\place_index" | Out-Null
    Copy-Item data\place_index\megaloc_emb.npy, data\place_index\meta.parquet "$app\data\place_index\"
} else { Write-Host "  (no data\place_index -- exact-spot street matching will be off)" -ForegroundColor Yellow }

$hub = "$env:USERPROFILE\.cache\huggingface\hub"
New-Item -ItemType Directory -Force "$app\models\huggingface\hub" | Out-Null
foreach ($m in "models--openai--clip-vit-large-patch14", "models--google--siglip-base-patch16-224") {
    if (-not (Test-Path "$hub\$m")) { throw "$m not in the HuggingFace cache -- run one analysis from source first" }
    Copy-Item -Recurse "$hub\$m" "$app\models\huggingface\hub\"
}
if ($placeOn) {
    if (-not (Test-Path "$hub\models--gberton--MegaLoc")) { throw "MegaLoc weights not in the HuggingFace cache -- run tools/pilot_megaloc.py once" }
    Copy-Item -Recurse "$hub\models--gberton--MegaLoc" "$app\models\huggingface\hub\"
}
if (-not (Test-Path "$env:USERPROFILE\.paddlex\official_models")) { throw "PaddleOCR models missing -- run one analysis from source first" }
New-Item -ItemType Directory -Force "$app\models\paddlex" | Out-Null
Copy-Item -Recurse "$env:USERPROFILE\.paddlex\official_models" "$app\models\paddlex\"
if (-not (Test-Path forensics_engine\edit_loc\weights\edit_loc_model.pt)) {     # bundled inside the exe by the spec
    Write-Host "  (no EDIT-LOC model -- the AI edit localisation card will show OFFLINE)" -ForegroundColor Yellow }

if (Test-Path "$rel\notebooks") { Remove-Item -Recurse -Force "$rel\notebooks" }
Copy-Item -Recurse notebooks "$rel\notebooks"

# full source code, for showing/explaining it at the milestone (the exe itself only holds compiled code)
$src = "$rel\source"
if (Test-Path $src) { Remove-Item -Recurse -Force $src }
New-Item -ItemType Directory -Force $src | Out-Null
Copy-Item backend.py, launcher.py, check_env.py, requirements.txt, README.md, run_app.bat, setup_env.bat, setup_env.ps1, build_exe.ps1 $src
foreach ($d in "desktop", "forensics_engine", "pakgeo", "tools", "packaging", "docs") {
    robocopy $d "$src\$d" /E /XD __pycache__ bfree commfor /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "copying $d failed (robocopy $LASTEXITCODE)" }
}
New-Item -ItemType Directory -Force "$src\data" | Out-Null
Copy-Item data\README.md "$src\data\"
"The data files are in ..\PAKGEO\data (not duplicated here)." | Set-Content -Encoding utf8 "$src\data\WHERE_IS_THE_DATA.txt"
$global:LASTEXITCODE = 0
Copy-Item packaging\HOW_TO_RUN.txt "$rel\HOW_TO_RUN.txt"

$size = (Get-ChildItem -Recurse $rel | Measure-Object Length -Sum).Sum / 1GB
Write-Host ("`nDone: {0} ({1:N1} GB). Zip that folder and copy it to the demo machine." -f $rel, $size) -ForegroundColor Green
