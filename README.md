# Comparative Analysis of Video Frame Interpolation Methods

Aplicație Python pentru interpolare video ×2 și comparația a patru metode:
**blending**, **optical flow Farnebäck**, **RIFE preantrenat** și **AMT-S preantrenat**.
Interfața Gradio permite compararea sincronizată a cadrelor, zoom comun și evaluarea
PSNR/SSIM/LPIPS față de cadre originale ascunse metodelor.

## Instalare și pornire

Folosește Python 3.10–3.12; configurația verificată local este Python 3.12 pe Apple Silicon.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[rife,amt,perceptual,demo]'
vfi setup-rife
vfi setup-amt
vfi setup-lpips
vfi app
```

Deschide **http://127.0.0.1:7860**. Dacă mediul virtual și modelele sunt deja pregătite:

```bash
.venv/bin/vfi app
```

FFmpeg este disponibil prin `imageio-ffmpeg`; instalarea separată nu este obligatorie.
`vfi setup-rife` descarcă sursa oficială și checkpoint-ul paper IFNet, cu versiune și
SHA-256 verificate. RIFE_m, HD și Practical-RIFE au arhitecturi diferite.

Dacă descărcarea Google Drive este limitată, descarcă [arhiva oficială RIFE](https://drive.google.com/file/d/1h42aGYPNJn2q8j_GVkS_yDu__G_UZ2GX/view),
pune `flownet.pkl` în `weights/rife/` și reia `vfi setup-rife`.

`vfi setup-amt` descarcă sursa AMT fixată la un commit și checkpoint-ul oficial
**AMT-S**; `vfi setup-lpips` pregătește AlexNet preantrenat pentru **LPIPS v0.1**.
Ponderile sunt verificate prin SHA-256, rămân în `weights/` și nu se pun în Git.
LPIPS folosește și ponderile perceptuale incluse în pachetul `lpips`, nu ponderi aleatoare.
Combinația verificată local este PyTorch **2.5.1**, torchvision **0.20.1**, LPIPS **0.1.4**.
Pentru actualizarea mediului existent cu această combinație:

```bash
source .venv/bin/activate
python -m pip install 'torch==2.5.1' 'torchvision==0.20.1'
python -m pip install -e '.[rife,amt,perceptual,demo]'
vfi setup-amt
vfi setup-lpips
```

## Exemple esențiale

În [test_videos/](test_videos/README.md) sunt două fragmente din secvența publică
**Mobile and Calendar**, cu mingea, trenul și calendarul:

- **mobile_original_30fps.mp4** — pentru evaluare cu cadre ascunse și metrici;
- **mobile_7_5fps.mp4** — pentru interpolarea unui videoclip cu FPS redus.

Ambele au aproximativ 4 secunde, 352×288 pixeli și nu au audio. Proveniența este
în README-ul exemplelor și în metadatele JSON.

## Comparație în aplicație

1. Încarcă un videoclip cu FPS constant, de maximum 5 secunde.
2. În **Compare methods**, selectează cel puțin două metode și apasă **Generate selected methods**.
3. În **Synchronized video playback**, apasă **Play**: originalul apare în prima
   coloană, urmat de rezultatele selectate, etichetate, într-un singur video cu
   Play/Pause, seek și replay comune.
   Folosește fullscreen pentru afișare mai mare; video-ul combinat se poate descărca.
4. Selectorul comun afișează același indice și timp în toate imaginile selectate.
5. Folosește **Next generated frame** și zoom-ul comun pentru a observa diferențele.
6. MP4-urile individuale se găsesc în **Full videos and downloads**.

Cadrele de inspecție sunt PNG-uri înainte de compresia MP4. Schimbarea selectorului
nu rulează din nou modelele. Playback-ul comun se construiește din aceleași cadre,
fără inferență suplimentară. Originalul păstrează cadența sursei: la evaluarea
7,5 → 15 FPS dintr-o sursă de ~30 FPS, montajul rulează la ~30 FPS, originalul
afișează toate cadrele sale, iar fiecare cadru al metodelor este repetat de două ori.
În modul fără referință, originalul este repetat la FPS-ul rezultatului ×2.
Nu se generează cadre pentru coloana originală. Etichetele indică FPS-ul fiecărei
surse și sunt în afara imaginii. Dacă exportul depășește finalul sursei, originalul
menține ultimul cadru, etichetat **END HOLD**.
Playerele individuale rămân disponibile separat. Fila **Single method** permite
procesarea cu o singură metodă.

### PSNR, SSIM și LPIPS pentru cadrul selectat

Încarcă **mobile_original_30fps.mp4** și selectează un mod **Evaluate** înainte de generare:

| Opțiune | Intrare pentru metode | Ieșire ×2 | Referință pentru cadrele generate |
|---|---|---|---|
| Keep one in 2 | ~15 FPS | ~30 FPS | Cadrele originale eliminate |
| Keep one in 4 | ~7,5 FPS | ~15 FPS | Cadrele originale de la mijlocul fiecărui interval |

Metodele primesc numai cadrele păstrate. Cadrele intermediare originale sunt folosite
exclusiv pentru evaluare. Cu stride 4, cadrul 25 din rezultat este comparat cu cadrul
50 din sursă. PSNR mai mare și SSIM mai aproape de 1 sunt preferabile. Pentru LPIPS, o valoare mai mică este mai bună;
0 indică imagini identice conform metricii. Bifează **Compute LPIPS** înainte de generare
pentru a include această metrică în modurile Evaluate.

Scorurile sunt calculate pe cadrul RGB întreg, în float32 `[0,1]`, înainte de compresie.
Zoom-ul nu le modifică. Cadrele originale copiate au PSNR infinit, SSIM 1 și LPIPS 0 (dacă este activat), etichetate
explicit; ultimul cadru repetat nu este evaluat. În modul **Interpolate uploaded video
(no reference)** se afișează **N/A**.

## Comenzi pentru procesare și benchmark

```bash
vfi video test_videos/mobile_7_5fps.mp4 --method amt --output outputs/mobile_amt.mp4

vfi prepare middlebury
vfi evaluate --manifest data/middlebury/manifest.json \
  --methods blending flow rife amt --device cpu --lpips --output results/my_m3_run
```

Middlebury OTHER conține 12 triplete complete cu referințe originale. Evaluarea exportă
CSV/JSON cu scoruri individuale și medii, parametrii experimentului, predicții
și comparații vizuale. `--lpips` este opțional; fără el se calculează PSNR și SSIM.
Scorurile și timpii sunt calculați pe aceleași triplete, fără redimensionare. Un director de
rezultate existent nu se suprascrie; folosește un nume nou pentru fiecare experiment.

### Subset Vimeo90K pentru evaluare

```bash
python -m pip install -e '.[vimeo]'
vfi prepare vimeo90k --count 200 --seed 2026
vfi evaluate --manifest data/vimeo90k/manifest.json \
  --methods blending flow rife amt --device cpu --lpips --output results/my_vimeo_run
```

Se aleg **200 din cele 3.782 de triplete de test**, cu seed fix, înaintea inferenței.
Fiecare metodă primește `im1` și `im3`, prezice cadrul de mijloc și este evaluată față
de `im2`. Cele 600 de imagini au rezoluția originală **448×256**, fără redimensionare
sau augmentare. Sunt triplete pentru benchmark, nu clipuri lungi pentru playback.

Datele provin din [oglinda Vimeo90K test](https://huggingface.co/datasets/paschalc24/vimeo-90k-test-full),
cu revizie și SHA-256 fixate. Prima pregătire descarcă aproximativ **1,8 GB** de arhive
din splitul de test și extrage numai imaginile selectate (aproximativ 96 MB pentru
selecția implicită). Nu se descarcă setul de antrenare. Manifestul păstrează seed-ul,
indicii, ID-urile originale și hash-urile imaginilor; repetarea pregătirii verifică
fișierele deja existente. Datele și rezultatele rămân ignorate de Git.

Pentru altă selecție, folosește un director separat, de exemplu:
`vfi prepare vimeo90k --count 100 --seed 2026 --root data/vimeo90k_100`.
Rezultatele descriu subsetul ales și nu reprezintă un scor pe întregul Vimeo90K.

`--device auto` selectează CUDA dacă este disponibil, altfel CPU. MPS nu este activat
pentru aceste adaptoare RIFE/AMT. `--threads 2` controlează firele PyTorch CPU.
Latența exclude I/O, metricile și încărcarea modelului. FPS-ul de procesare înseamnă
cadre intermediare generate/secundă, separat de FPS-ul videoclipului exportat.

## Structură și limite

- `vfi/`: metode, imagini, date, video, comparație, metrici, CLI și interfață.
- `pyproject.toml`: dependențe și configurarea comenzii `vfi`.
- `test_videos/`: cele două clipuri și proveniența lor.

AMT-S primește RGB `[0,1]`, interpolare la mijloc, fără TTA sau redimensionare;
padding-ul este simetric cu replicare, până la multiplu de 16 (minimum 128×128).
LPIPS-AlexNet primește aceleași cadre RGB, normalizate intern la `[-1,1]`;
pentru imagini sub 64×64 aplică padding prin replicare, identic ambelor imagini.
Scorurile sunt salvate la generare: sliderul și zoom-ul nu recalculează nici modelele,
nici metricile. LPIPS este **N/A** dacă este dezactivat sau nu există referință.

Demo-ul limitează durata, rezoluția și memoria; exportul H.264 este fără audio.
Videoclipurile cu FPS variabil trebuie convertite la CFR înainte. Optical flow este un
baseline fără tratare explicită a ocluziunilor. Setul mic Middlebury susține concluzii
preliminare, nu un clasament general.

