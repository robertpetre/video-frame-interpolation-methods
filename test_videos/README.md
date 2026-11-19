# Videoclip pentru comparația metodelor

Sursa: **Mobile and Calendar**, din [colecția publică Xiph](https://media.xiph.org/video/derf/).
Fișier original: https://media.xiph.org/video/derf/y4m/mobile_cif.y4m

Clipul are un calendar, o minge, un tren de jucărie și un fundal cu detalii fine.
Fragmentele pregătite au aproximativ patru secunde, 352×288 pixeli, fără audio.

1. Încarcă **mobile_7_5fps.mp4** în aplicație. Este varianta recomandată pentru a observa artefactele.
2. Procesează același fișier cu blending, flow și RIFE.
3. Urmărește cifrele calendarului, conturul mingii și marginile trenului.
4. Folosește selectorul comun de cadre și zoom-ul pentru a inspecta toate cele trei rezultate.

Pentru evaluare PSNR/SSIM, încarcă **mobile_original_30fps.mp4** și alege **Evaluate: keep one in 2 original frames** sau **Evaluate: keep one in 4 original frames**. Cadrul ascuns de la mijloc este folosit ca referință pentru evaluare.

FPS-urile din nume sunt rotunjite: sursa Y4M are 30000/1001 FPS, iar varianta redusă are aproximativ 7,493 FPS. Aceasta păstrează unul din patru cadre, cu durata conservată. Fișierul JSON păstrează proveniența și hash-ul sursei. Evaluarea pe aceste clipuri este separată de benchmark-ul Middlebury.

Recrearea clipurilor: `.venv/bin/python scripts/prepare_test_clip.py`.

Scriptul generează și o variantă intermediară la ~15 FPS, care rămâne locală și este ignorată în Git. Exemplele esențiale incluse sunt originalul și varianta de ~7,5 FPS.
