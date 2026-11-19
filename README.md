# Comparative Analysis of Video Frame Interpolation Methods

Aplicație Python pentru interpolare video ×2 și comparația a trei metode:
**blending**, **optical flow Farnebäck** și **RIFE preantrenat**.
Interfața Gradio permite compararea sincronizată a cadrelor, zoom comun și evaluarea
PSNR/SSIM față de cadre originale ascunse metodelor.

## Instalare și pornire

Folosește Python 3.10–3.12; configurația verificată local este Python 3.12 pe Apple Silicon.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[rife,demo]'
vfi setup-rife
vfi app
```

Deschide **http://127.0.0.1:7860**. Dacă mediul virtual și RIFE sunt deja pregătite:

```bash
.venv/bin/vfi app
```

FFmpeg este disponibil prin `imageio-ffmpeg`; instalarea separată nu este obligatorie.
`vfi setup-rife` descarcă sursa oficială și checkpoint-ul paper IFNet, cu versiune și
SHA-256 verificate. RIFE_m, HD și Practical-RIFE au arhitecturi diferite.

Dacă descărcarea Google Drive este limitată, descarcă [arhiva oficială RIFE](https://drive.google.com/file/d/1h42aGYPNJn2q8j_GVkS_yDu__G_UZ2GX/view),
pune `flownet.pkl` în `weights/rife/` și reia `vfi setup-rife`.

## Exemple esențiale

În [test_videos/](test_videos/README.md) sunt două fragmente din secvența publică
**Mobile and Calendar**, cu mingea, trenul și calendarul:

- **mobile_original_30fps.mp4** — pentru evaluare cu cadre ascunse și metrici;
- **mobile_7_5fps.mp4** — pentru interpolarea unui videoclip cu FPS redus.

Ambele au aproximativ 4 secunde, 352×288 pixeli și nu au audio. Proveniența este
în README-ul exemplelor și în metadatele JSON.

## Comparație în aplicație

1. Încarcă un videoclip cu FPS constant, de maximum 5 secunde.
2. În **Compare all 3 methods**, apasă **Generate all 3 methods**.
3. Selectorul comun afișează același indice și timp în toate cele trei imagini.
4. Folosește **Next generated frame** și zoom-ul comun pentru a observa diferențele.
5. Cele trei MP4-uri se găsesc în **Full videos and downloads**.

Cadrele de inspecție sunt PNG-uri înainte de compresia MP4. Schimbarea selectorului
nu rulează din nou modelele. Playerele video sunt independente; inspecția sincronizată
folosește cele trei imagini. Fila **Single method** permite procesarea cu o singură metodă.

### PSNR și SSIM pentru cadrul selectat

Încarcă **mobile_original_30fps.mp4** și selectează un mod **Evaluate** înainte de generare:

| Opțiune | Intrare pentru metode | Ieșire ×2 | Referință pentru cadrele generate |
|---|---|---|---|
| Keep one in 2 | ~15 FPS | ~30 FPS | Cadrele originale eliminate |
| Keep one in 4 | ~7,5 FPS | ~15 FPS | Cadrele originale de la mijlocul fiecărui interval |

Metodele primesc numai cadrele păstrate. Cadrele intermediare originale sunt folosite
exclusiv pentru evaluare. Cu stride 4, cadrul 25 din rezultat este comparat cu cadrul
50 din sursă. PSNR mai mare și SSIM mai aproape de 1 sunt preferabile.

Scorurile sunt calculate pe cadrul RGB întreg, în float32 `[0,1]`, înainte de compresie.
Zoom-ul nu le modifică. Cadrele originale copiate au PSNR infinit și SSIM 1, etichetate
explicit; ultimul cadru repetat nu este evaluat. În modul **Interpolate uploaded video
(no reference)** se afișează **N/A**.

## Comenzi pentru procesare și benchmark

```bash
vfi video test_videos/mobile_7_5fps.mp4 --method rife --output outputs/mobile_rife.mp4

vfi prepare middlebury
vfi evaluate --manifest data/middlebury/manifest.json \
  --methods blending flow rife --device cpu --output results/my_run
```

Middlebury OTHER conține 12 triplete complete cu referințe originale. Evaluarea exportă
CSV/JSON, parametrii experimentului, predicții și comparații vizuale. Un director de
rezultate existent nu se suprascrie; folosește un nume nou pentru fiecare experiment.

`--device auto` selectează CUDA dacă este disponibil, altfel CPU. MPS nu este activat
pentru sursa RIFE aleasă. `--threads 2` controlează firele PyTorch CPU.
Latența exclude I/O, metricile și încărcarea modelului. FPS-ul de procesare înseamnă
cadre intermediare generate/secundă, separat de FPS-ul videoclipului exportat.

## Structură și limite

- `vfi/`: metode, imagini, date, video, comparație, metrici, CLI și interfață.
- `pyproject.toml`: dependențe și configurarea comenzii `vfi`.
- `test_videos/`: cele două clipuri și proveniența lor.

Demo-ul limitează durata, rezoluția și memoria; exportul H.264 este fără audio.
Videoclipurile cu FPS variabil trebuie convertite la CFR înainte. Optical flow este un
baseline fără tratare explicită a ocluziunilor. Setul mic Middlebury susține concluzii
preliminare, nu un clasament general.

