# Keplerian Tomato Traveling Salesperson Problem (ESA SpOC-4 Challenge)

Ky projekt trajton problemin e optimizimit hapësinor **Keplerian Tomato Traveling Salesperson Problem (KTTSP)**, të prezantuar nga **Advanced Concepts Team (ACT)** i ESA-s (Agjencia Evropiane e Hapësirës), në kuadër të sfidës **SpOC-4 (Space Optimisation Competition)**.

Qëllimi i projektit është gjetja e një renditjeje të vizitimit të të gjitha objekteve që lëvizin në orbita Kepleriane, duke minimizuar kohëzgjatjen e përgjithshme të misionit dhe duke respektuar kufizimet fizike të problemit.

<a name="ekzekutimi"></a>
## Instalimi dhe ekzekutimi i projektit

Për të qenë në gjendje të ekzekutoni projektin, duhet të jenë të instaluara libraritë e mëposhtme të Python-it:

- pykep
- pygmo
- numpy
- scipy
- networkx
- matplotlib
- plotly

Këto librari shërbejnë për llogaritjen e trajektoreve orbitale, zgjidhjen e problemit të Lambert-it, optimizimin numerik, përpunimin e të dhënave, analizën e grafeve dhe vizualizimin statik e interaktiv të rezultateve.

Projekti është zhvilluar dhe testuar në Ubuntu përmes **Windows Subsystem for Linux (WSL)**. Për ekzekutimin e algoritmeve të implementuara në C++ nevojitet gjithashtu kompajleri `g++` me mbështetje për C++17 dhe OpenMP. Duhet të jetë i instaluar edhe Conda (p.sh. Miniforge) në mjedisin Linux.

Projekti ekzekutohet duke ndjekur këta hapa:

1. Në Visual Studio Code zgjidhni `Connect to WSL using Distro...`.
2. Zgjidhni Ubuntu.
3. Hapni direktoriumin e projektit.
4. Instaloni mjedisin dhe libraritë e nevojshme nga terminali:

   ```bash
   conda env create -f environment.yml
   ```

5. Aktivizoni mjedisin:

   ```bash
   conda activate kttsp
   ```

6. Ekzekutoni projektin:

   ```bash
   python main.py
   ```

Pas ekzekutimit, ndiqni udhëzimet në terminal për të parë rezultatet finale, për të validuar zgjidhjet, për të ekzekutuar algoritmet për instancat Easy, Medium dhe Hard, si dhe për të hapur vizualizimet interaktive 3D.

Në terminal shfaqet menyja kryesore:

```text
KEPLERIAN TOMATO TSP
ESA SpOC-4 Challenge
Dea Lajqi — Design and Analysis of Algorithms

1. Display final results
2. Validate solutions
3. Run Easy algorithm
4. Run Medium algorithm
5. Run Hard algorithm
6. View visualizations
0. Exit
```

| Opsioni | Funksioni |
|:--|:--|
| 1 | Lexon zgjidhjet aktuale dhe shfaq kohëzgjatjen e misionit, fluturimit dhe pritjes. |
| 2 | Rivlerëson një ose të gjitha instancat me evaluatorin ESA dhe kontrollin strikt. |
| 3 | Ekzekuton Timed Subset Composition mbi një bankë të vogël transferimesh të matura. |
| 4 | Ekzekuton Joint Partition Grid mbi një bankë të vogël transferimesh të matura. |
| 5 | Ekzekuton Joint Clock Refinement mbi itinerarin Hard. |
| 6 | Hap HTML-të interaktive dhe dosjen e figurave ekzistuese. |
| 0 | Mbyll programin. |

Opsionet 3–5 paraqesin metodat e përdorura gjatë zhvillimit, algoritmin që ekzekutohet në atë moment, progresin dhe përmbledhjen e matur të ekzekutimit. Ato nisen nga rekordi aktual, ruajnë rezultatet në një dosje të re `algorithms/core/runs/` dhe nuk i mbishkruajnë zgjidhjet finale. Kandidatët më të shpejtë të ruajtur rivlerësohen para se të raportohen si përmirësime. Demonstrimi nuk është riprodhim i plotë i kërkimit historik; një buxhet i shkurtër nuk garanton përmirësim. Buxheti i kërkimit nuk përfshin domosdoshmërisht përgatitjen, kompilimin dhe validimin.

Komandat jointeraktive mbeten të disponueshme:

```bash
python -B main.py --mode results
python -B main.py --instance all --mode validate --require-strict
python -B main.py --instance easy --mode demo --seconds 5
python -B main.py --instance medium --mode demo --seconds 5
```

Për parametrat e kërkimit dhe riprodhimin shih [`docs/LAUNCHER.md`](algorithms/core/docs/LAUNCHER.md) dhe `python -B main.py --help`.

### Varësitë dhe versionet

Versionet e dokumentuara në mjedisin e zhvillimit janë:

| Varësia | Versioni |
|:--|:--|
| Python | 3.11.18 |
| PyKEP | 2.6.4 |
| NumPy | 2.3.5 |
| SciPy | 1.17.1 |
| PyGMO | 2.20.0 |
| NetworkX | 3.6.1 |
| Matplotlib | 3.11.2 |
| Plotly | 7.2.0 |

PyKEP 2.6.4 kërkohet nga integrimi me evaluatorin. Mjedisi ekzistues i zhvillimit quhet `kttsp-medium`. Gjenerimi historik i bankave native kërkon edhe bibliotekën Keplerian Toolbox të mjedisit PyKEP. Eksperimentet GPU kërkojnë CUDA dhe bibliotekat CuPy/Numba; eksperimentet CP-SAT përdorin OR-Tools 9.15.6755. Këto varësi eksperimentale nuk nevojiten për validimin e zakonshëm të zgjidhjeve të paketuara.

### Gjenerimi i figurave

```bash
(
  cd algorithms/core
  python -B plot_results.py
  python -B plot_orbits.py --interactive
  python -B plot_convergence.py
  python -B plot_gpu_performance.py
)
```

Këto komanda janë ekzekutuar me sukses me zgjidhjet e paketuara të 7 dhjetorit 2026. Figurat ruhen në `plots/`. Për gjenerim në një direktori të veçantë, ndërfaqja e dokumentuar e launcher-it është:

```bash
python -B main.py --mode visualize --instance all --out runs/updated-figures
```

### Riprodhimi i fushatave fituese

Skriptet historike të kërkimit janë:

```bash
(
  cd algorithms/core
  bash easy_subset_composition/reproduce.sh easy_subset_composition/reproduction
  bash medium_ordered_merge/reproduce.sh medium_ordered_merge/reproduction
)
```

Këto komanda kërkojnë hyrjet e arkivuara të përshkruara në README-të e metodave, varësitë native dhe buxhete më të mëdha llogaritëse. Nuk duhen trajtuar si teste të shpejta të një checkout-i minimal. Për validimin e rekordit përdoret komanda e [seksionit të validimit](#validimi).
---

## Përmbajtja

- [Instalimi dhe ekzekutimi i projektit](#ekzekutimi)
- [Struktura e projektit](#struktura)
- [Hyrje në sfidën ESA SpOC-4](#hyrje)
- [Nga TSP klasik te KTTSP](#tsp)
- [Baza shkencore dhe modeli orbital](#orbita)
- [Formulimi matematikor i optimizimit](#formulimi)
- [Përdorimi i algoritmeve të optimizimit](#metodologjia)
- [Analiza e kompleksitetit kohor dhe hapësinor](#kompleksiteti)
- [Analizë e optimizimit – Rasti Easy](#easy)
- [Analizë e optimizimit – Rasti Medium](#medium)
- [Analizë e optimizimit – Rasti Hard](#hard)
- [Analiza krahasuese e rezultateve](#rezultatet)
- [Paralelizimi dhe performanca CPU/GPU](#gpu)
- [Vizualizimet orbitale 3D](#vizualizimet)
- [Validimi dhe korrektësia](#validimi)
- [Riprodhueshmëria, kufizimet dhe përfundimet](#perfundimet)
- [Referencat dhe mirënjohjet](#referencat)

---

**Arkivi historik:** Versioni aktual përmban një përzgjedhje të eksperimenteve dhe rezultateve. Skriptet dhe rezultatet e tjera të ruajtura në Git gjenden në commit-in historik të përshkruar te [Arkivi i eksperimenteve](algorithms/core/docs/ARCHIVE.md). Disa komanda historike kërkojnë atë version dhe hyrjet lokale.

<a name="struktura"></a>
## Struktura e projektit

Pamje e përzgjedhur e strukturës aktuale (jo inventar i plotë i eksperimenteve):

```text
keplerian-tomato-tsp/
├── algorithms/
│   ├── easy.py                  # Timed Subset Composition
│   ├── medium.py                # Joint Partition Grid
│   ├── hard.py                  # Joint Clock Refinement
│   └── core/                    # Implementimet, evaluatorët, testet dhe dokumentimi
├── plots/                       # Grafikat dhe HTML interaktive 3D
├── problems/                    # Tri instancat origjinale
├── solutions/                   # Tri zgjidhjet finale
├── main.py                      # Programi kryesor i plotë
├── environment.yml
├── README.md
└── .gitignore
```

**Organizimi i versionit për dorëzim.** Komanda `python main.py` ekzekutohet nga rrënja e repository-t. [Kodi i plotë i programit kryesor](main.py) është në rrënjë; `algorithms/core/main.py` ruhet vetëm për kompatibilitet me skriptet historike. Hyrjet për Easy, Medium dhe Hard janë në `algorithms/`; implementimet dhe modulet ndihmëse ruhen në `algorithms/core/`. Zgjidhjet, problemet dhe figurat gjenden direkt në rrënjë. Evaluatorët origjinalë përdorin kopjet identike të instancave në strukturën e tyre të brendshme. Rrugët e eksperimenteve historike interpretohen nga `algorithms/core/`. Për testet përdoret `(cd algorithms/core && python -B -m unittest discover -s tests -v)`. Versioni i plotë para pastrimit, me skriptet dhe rezultatet historike të gjurmuara, ruhet në [commit-in `2bcdae7`](https://github.com/dea-lajqi/keplerian-tomato-tsp/tree/2bcdae7ca4a181f9943c90d45cf675742b98a748). Disa eksperimente të vjetra dhe rezultate të ndërmjetme nuk përfshihen në versionin aktual; riprodhimi i tyre mund të kërkojë edhe banka dhe checkpoint-e lokale që nuk kanë qenë të gjurmuara në Git. Demonstrimet e shkurtra nuk janë riprodhim i plotë i fushatave historike.

**Ekzekutimi sipas instancës:** `python algorithms/easy.py --seconds 5`, `python algorithms/medium.py --seconds 5` dhe `python algorithms/hard.py --seconds 20`.

**Navigimi:** [Algoritmet](algorithms/README.md) · [Easy](algorithms/core/easy_subset_composition/README.md) · [Medium](algorithms/core/medium_ordered_merge/README.md) · [Hard](algorithms/core/hard_solver/README.md) · [Figurat](plots/) · [Zgjidhjet finale](solutions/) · [Arkivi](algorithms/core/docs/ARCHIVE.md).


Për validimin e zgjidhjeve të ruajtura nuk kërkohen bankat e mëdha të gjeneruara gjatë optimizimit. Për riprodhimin e kërkimeve historike, disa nga këto banka dhe checkpoint-e janë parakushte; shih dokumentimin përkatës. Struktura e plotë varet nga përmbajtja e checkout-it.
---

<a name="hyrje"></a>
## Hyrje në sfidën ESA SpOC-4

Në problemet e planifikimit të misioneve hapësinore, renditja e objekteve që duhen vizituar dhe koha e transferimit ndërmjet tyre ndikojnë drejtpërdrejt në realizueshmërinë e misionit. Në KTTSP, objektet abstrakte të quajtura *tomatoes* lëvizin në orbita rreth Hënës. Një mjet hapësinor duhet të realizojë një takim orbital (*rendezvous*) me secilin objekt, pa e tejkaluar buxhetin e lejuar të ndryshimit të shpejtësisë për transferimet.

Sfida përmban tri instanca me përmasa të ndryshme. Të dhënat orbitale dhe evaluatorët origjinalë përbëjnë bazën e projektit. Algoritmet e zhvilluara për kërkimin nuk i ndryshojnë rregullat e evaluatorit.
---

<a name="tsp"></a>
## Nga TSP klasik te KTTSP

Në problemin klasik të shitësit udhëtues (*Traveling Salesperson Problem*, TSP), jepet një graf me kosto të njohura të brinjëve dhe kërkohet një turne me kosto minimale. TSP klasik i optimizimit është NP-hard; enumerimi i drejtpërdrejtë i permutacioneve ka rritje faktoriale.

| Tipari | TSP klasik | KTTSP |
|:--|:--|:--|
| Nyjet | Qytete fikse | Objekte në lëvizje orbitale |
| Kostoja | Distancë ose peshë fikse | Varet nga epoka dhe kohëzgjatja e transferimit |
| Variablat | Renditja e nyjeve | Renditja, nisjet dhe kohët e fluturimit |
| Itinerari | Zakonisht cikël Hamiltonian | Rrugë Hamiltoniane e hapur |
| Kufizimet | Sipas variantit të TSP-së | Kronologjia, Δv, përjashtimet, horizonti kohor |
| Pritja | Zakonisht nuk modelohet | Mund të jetë e nevojshme për një dritare orbitale |

Një renditje e mirë gjeometrikisht nuk garanton një itinerar të realizueshëm. Edhe kur dy transferime janë individualisht të realizueshme, mund të mos kombinohen kronologjikisht. Prandaj renditja dhe orari duhet të optimizohen së bashku.
---

<a name="orbita"></a>
## Baza shkencore dhe modeli orbital

### Elementet Kepleriane

Çdo objekt përshkruhet me gjashtë elemente orbitale:

| Simboli | Kuptimi |
|:--|:--|
| $a$ | Gjysmëboshti i madh i orbitës |
| $e$ | Ekscentriciteti |
| $i$ | Inklinacioni |
| $\Omega$ | Gjatësia e nyjës ngjitëse |
| $\omega$ | Argumenti i periapsidës |
| $M_0$ | Anomalia mesatare në epokën fillestare |

Për modelin ideal me dy trupa, lëvizja mesatare është $n_o=\sqrt{\mu/a^3}$. Nëse koha shprehet në sekonda, anomalia mesatare në epokën $t$ llogaritet si:

$$M(t)=M_0+n_o(t-t_0).$$

Anomalia ekscentrike $E_a$ gjendet nga ekuacioni i Kepler-it:

$$E_a-e\sin E_a=M(t).$$

Prej saj llogariten pozicioni dhe shpejtësia në planin orbital, të cilat transformohen në sistemin inercial me qendër në Hënë. Për llogaritjet me SI, koha në ditë shndërrohet në sekonda. Konstanta gravitacionale e përdorur nga modeli i vizualizimit është $\mu=4.9048695\cdot10^{12}\ \mathrm{m^3/s^2}$.

### Problemi i Lambert-it

Për një transferim nga objekti $u$ te objekti $v$, jepen pozicioni i nisjes $\mathbf r_u(d)$, pozicioni i mbërritjes $\mathbf r_v(d+\tau)$ dhe koha e fluturimit $\tau$. Problemi i Lambert-it përcakton shpejtësitë e nevojshme në skajet e transferimit orbital. Për një degë të caktuar, kostoja impulsive është:

$$
\Delta v_{uv}(d,\tau)=\left\|\mathbf v_{L,0}-\mathbf v_u(d)\right\|_2+
\left\|\mathbf v_v(d+\tau)-\mathbf v_{L,1}\right\|_2.
$$

Ku $\mathbf v_{L,0}$ dhe $\mathbf v_{L,1}$ janë shpejtësitë e trajektores së Lambert-it. PyKEP 2.6.4 përdoret në evaluatorin e projektit. Gjeneruesit numerikë kërkojnë ndër degë dhe drejtime të transferimit; kandidatët për zgjidhjet përfundimtare rivlerësohen sipas evaluatorit origjinal.

### Kufijtë fizikë për eliminimin e kandidatëve

Momenti këndor specifik $\mathbf h=\mathbf r\times\mathbf v$ ruhet përgjatë një trajektoreje ideale me dy trupa. Duke zbatuar pabarazinë trekëndore në ndryshimet impulsive të momentit këndor në të dy skajet, përftohet kufiri i poshtëm:

$$
\Delta v_{uv}\geq\frac{\|\mathbf h_u-\mathbf h_v\|}{\max(a_u(1+e_u),a_v(1+e_v))}.
$$

Nëse kufiri tejkalon pragun përkatës, çifti mund të eliminohet pa zgjidhur problemin e Lambert-it. Kalimi i këtij testi është vetëm kusht i nevojshëm, jo provë që ekziston një transferim i realizueshëm në një epokë të caktuar.
---

<a name="formulimi"></a>
## Formulimi matematikor i optimizimit

Për $N$ objekte, një zgjidhje përbëhet nga permutacioni $p=(p_0,\ldots,p_{N-1})$ dhe dy vektorë me $N-1$ elemente: kohët e nisjes $d_i$ dhe kohët e fluturimit $\tau_i$. Mbërritja e transferimit $i$ është $a_i=d_i+\tau_i$.

Funksioni objektiv është minimizimi i epokës së mbërritjes së fundit:

$$\min T=d_{N-2}+\tau_{N-2}.$$

Kufizimet janë:

$$\{p_0,\ldots,p_{N-1}\}=\{0,\ldots,N-1\},\qquad p_i\neq p_j\ (i\neq j).$$

$$d_0\geq0,\qquad \tau_i\geq\tau_{\min},\qquad d_{i+1}\geq d_i+\tau_i,\qquad T\leq H.$$

$$\Delta v_i\leq600\ \mathrm{m/s},\qquad \sum_{i=0}^{N-2}\mathbf 1[\Delta v_i>100\ \mathrm{m/s}]\leq5.$$

Transferimet me $\Delta v\leq100\ \mathrm{m/s}$ janë normale; deri në pesë transferime mund të jenë të jashtëzakonshme, me kosto mbi 100 dhe jo më të madhe se 600 m/s. Objekti fillestar mund të zgjidhet lirisht dhe nuk kërkohet kthimi në të.

| Instanca | Epoka fillestare [ditë] | Fluturimi minimal [ditë] | Horizonti $H$ [ditë] |
|:--|--:|--:|--:|
| Easy | 0 | 0.001 | 200 |
| Medium | 0 | 0.01 | 500 |
| Hard | 0 | 0.0006944444444444445 | 3000 |

Kohëzgjatja mund të ndahet në kohë fluturimi dhe kohë pritjeje, duke përfshirë vonesën fillestare:

$$T_{flight}=\sum_{i=0}^{N-2}\tau_i,\qquad T_{wait}=d_0+\sum_{i=0}^{N-3}(d_{i+1}-d_i-\tau_i),\qquad T=T_{flight}+T_{wait}.$$
---

<a name="metodologjia"></a>
## Përdorimi i algoritmeve të optimizimit

### Rrjedha e përpunimit

```mermaid
flowchart TD
    A[Të dhënat orbitale ESA] --> B[Dekompozimi orbital dhe kufijtë fizikë]
    B --> C[Mostrimi i kohëve të nisjes dhe fluturimit]
    C --> D[Transferimet Lambert: CPU / GPU]
    D --> E[Profilet e transferimeve dhe filtrimi i dominimit]
    E --> F[Programimi dinamik, beam search dhe optimizimi lokal]
    F --> G[Rikonstruktimi i itinerarit dhe orarit]
    G --> H{Validimi origjinal dhe strikt}
    H -->|Kalon dhe përmirëson| I[Ruajtja e kandidatit të ri]
    H -->|Nuk kalon| J[Refuzimi ose rafinimi i kandidatit]
    J --> C
    I --> K[Statistikat dhe vizualizimet]
```

### Bankat kohore dhe profilet e transferimeve

Një ngjarje e transferimit ruan çiftin e orientuar $(u,v)$, kohën e nisjes, kohën e fluturimit dhe koston Δv. Për secilin çift dhe klasë të transferimit, një ngjarje që niset më vonë dhe mbërrin më herët dominon një ngjarje që niset më herët dhe mbërrin më vonë. Profilet kompakte mund të kërkohen me kërkim binar; disa implementime përdorin edhe tabela të parapërllogaritura dhe minimumet e prapashtesave.

Le të jetë $A_{uv}^{k}(t)$ mbërritja më e hershme e një ngjarjeje në bankë nga $u$ te $v$, me nisje jo më herët se $t$, ku $k=0$ është transferim normal dhe $k=1$ transferim i jashtëzakonshëm. Në mungesë të një transferimi të tillë, funksioni kthen $+\infty$.

### Programimi dinamik i varur nga koha

Gjendja $F(S,v,b)$ ruan kohën më të hershme të mbërritjes pasi janë vizituar saktësisht objektet e bashkësisë $S$, objekti i fundit është $v$ dhe janë përdorur $b$ përjashtime.

$$F(\{v\},v,0)=0.$$

Për çdo objekt të pavizituar $w$ dhe klasë $k$, ku $b+k\leq5$, zbatohet:

$$F(S\cup\{w\},w,b+k)\gets\min\{F(S\cup\{w\},w,b+k),A_{vw}^k(F(S,v,b))\}.$$

Zgjidhja në bankën e ngjarjeve është minimumi mbi të gjitha gjendjet që mbulojnë të gjithë objektet. Pritja e lejuar justifikon dominimin: për të njëjtën bashkësi, objekt të fundit dhe buxhet të përdorur, mbërritja më e hershme nuk është më e keqe se mbërritja e vonshme, sepse mund të presë deri në të njëjtën nisje të ardhshme. Ruajtja e paraardhësve mundëson rikonstruktimin e orarit.

```text
F ← hartë e gjendjeve, me vlerë fillestare ∞
për çdo objekt v:
    F[{v}, v, 0] ← 0
për çdo madhësi të bashkësisë S në rend rritës:
    për çdo gjendje të arritshme (S, v, b):
        për çdo w që nuk ndodhet në S:
            për çdo k në {0, 1} me b + k ≤ 5:
                t ← A[v,w,k](F[S,v,b])
                nëse t < F[S ∪ {w},w,b+k]:
                    përditëso gjendjen dhe paraardhësin
kthe itinerarin me mbërritjen minimale të plotë
```

Kjo është recurrence bazë e modelit; implementimet fituese përdorin dekompozim, prerje dhe kufij shtesë në vend të enumerimit të të gjitha gjendjeve.

### Kërkimi heuristik dhe rafinimi

- **Beam search:** ruan një numër të kufizuar të rrugëve të pjesshme, të renditura sipas kohës së mbërritjes, realizueshmërisë dhe burimeve të mbetura.
- **Kërkimi dykahësh:** ndërton prefikse nga nisja dhe sufikse nga afati i mbërritjes; bashkon vetëm gjendjet kronologjikisht të përputhshme.
- **Kërkimi lokal dhe rindërtimi i segmenteve:** ndryshojnë renditje të kufizuara, duke ruajtur pjesë të dobishme të itinerarit.
- **Optimizimi i vazhdueshëm:** rafinon kohët e nisjes dhe fluturimit në dritare të zgjedhura, përfshirë procedura të optimizimit të kufizuar numerik.
- **Dekompozimi orbital:** shfrytëzon kufijtë fizikë, shtresat orbitale dhe inklinacionin për të reduktuar hapësirën e kërkimit.

Asnjë kandidat i relaksuar që tejkalon kufizimet nuk konsiderohet rekord i vlefshëm vetëm sepse ka kohëzgjatje më të shkurtër.
---

<a name="kompleksiteti"></a>
## Analiza e kompleksitetit kohor dhe hapësinor

Përdorim $N$ për numrin e objekteve, $B$ për buxhetin e përjashtimeve (këtu 5), $m$ për madhësinë e një grupi, $M$ për madhësinë maksimale të një profili kohor, $P$ për gjerësinë e beam search, $K$ për kandidatët e radhës dhe $Q$ për kombinimet kohore për kandidat.

| Metoda | Kompleksiteti kohor | Hapësira e gjendjeve / memories |
|:--|:--|:--|
| Enumerimi i permutacioneve | $O(N!)$ renditje; vlerësimi kushton shtesë | $O(N)$ për një renditje me DFS |
| Beam search i thjeshtuar | $O(NPKQ)$ vlerësime transferimi, pa koston e renditjes | $O(PN)$ për rrugët aktive, pa kandidatët e përkohshëm |
| DP i plotë mbi bankë, kërkim binar | $O((B+1)N^2 2^N\log M)$ | $O((B+1)N2^N)$ |
| DP i kufizuar në një grup | $O((B+1)m^2 2^m\log M)$ | $O((B+1)m2^m)$ |
| Easy, një drejtim pas kontraktimit | $O((B+1)N^2 2^{43}\log M)$ | $O((B+1)N2^{43})$ |
| Ndërthurje e $k$ listave me gjatësi $n_j$ | $O(k^2(B+1)\prod_j(n_j+1)\log M)$, pa punën brenda blloqeve | Gjendje proporcionale me $k(B+1)\prod_j(n_j+1)$ |
| Medium, DAG i ndarjeve | Shuma e kostove të DP-së së nënbashkësive mbi harqet dhe propagimi i kufijve | Tabela e grupit aktiv dhe etiketat e DAG-ut |

Për DP me lookup konstant, faktori $\log M$ hiqet nga puna e tranzicioneve, por duhet llogaritur kostoja e ndërtimit dhe ruajtjes së tabelave. Një rrjet naiv me $L$ epoka të mundshme të nisjes dhe mbërritjes për të gjitha çiftet ka $O(N^2L^2)$ kombinime. Kostoja e një zgjidhjeje numerike Lambert dhe ndërtimi i bankave nuk përfshihen në kufijtë e tabelës për kërkimin kombinatorik.

Për Easy, kontraktimi i 40 objekteve individuale dhe tri blloqeve të brendshme e ul numrin potencial të maskave nga $2^{49}$ në $2^{43}$, pra me faktor 64; kjo nuk nënkupton automatikisht përshpejtim 64 herë në praktikë. Kërkimi dykahësh gjithashtu ka kosto bashkimi të maskave komplementare. Për Medium, ndarja në grupe më të vogla shmang tabelën globale $2^{181}$, por kufizon familjen e bashkësive të përfaqësuara në DAG. Prerjet dhe dominimi reduktojnë gjendjet faktike, jo kompleksitetin eksponencial në rastin më të keq.
---

<a name="easy"></a>
## Analizë e optimizimit – Rasti Easy

### Struktura orbitale

Instanca përmban 40 objekte në shtresën e jashtme dhe tri grupe të brendshme me nga tre objekte:

- `[16, 27, 32]`
- `[4, 11, 17]`
- `[18, 23, 34]`

Kufiri i llogaritur për kalimin më të lirë ndërmjet shtresave është 235.248 m/s; për kalimet direkte ndërmjet grupeve të ndryshme të brendshme është të paktën 1132.619 m/s. Kjo do të thotë se kalimet ndërmjet shtresave konsumojnë përjashtime, ndërsa transferimi direkt ndërmjet grupeve të brendshme nuk e plotëson as pragun 600 m/s. Katër ose më shumë blloqe të vizitave të brendshme kërkojnë së paku gjashtë kalime ndërmjet shtresave edhe kur të dy skajet e itinerarit janë të brendshme. Me vetëm pesë përjashtime, secili grup i brendshëm duhet të vizitohet si një bllok i pandërprerë.

Grafi i nevojshëm i transferimeve normale në shtresën e jashtme përmban 28 nyje artikulimi. Ky fakt shpjegon pse ndryshimet e renditjes duhen bërë duke marrë parasysh lidhshmërinë e pjesës së mbetur të grafit.

### Algoritmi fitues

Metoda kontrakton secilin nga tre grupet e brendshme në një bllok, por provon të gjashtë permutacionet e mundshme të tij dhe ruan endpoint-et dhe buxhetet reale. Kërkimi i përparmë mban mbërritjen më të hershme; kërkimi i prapmë mban nisjen më të vonshme të përputhshme me afatin e caktuar.

Për gjendje komplementare $(S,u,b,t)$ dhe $(\bar S,v,f,T_b)$, një ngjarje lidhëse me nisje $d$, mbërritje $a$ dhe klasë $k$ pranohet nëse:

$$d\geq t,\qquad a\leq T_b,\qquad b+f+k\leq5.$$

```text
ndërto profilet e transferimeve dhe kontrakto tri grupet e brendshme
për secilën topologji dhe afat të testuar:
    F ← gjendjet e përparme, me mbërritje minimale
    R ← gjendjet e prapme, me nisje maksimale
    për çdo çift maskash komplementare në thellësitë e prerjes:
        provo endpoint-et, burimet dhe transferimet lidhëse
        nëse kronologjia dhe buxheti janë të realizueshme:
            rikonstrukto itinerarin
            rivlerëso me evaluatorin origjinal dhe auditin strikt
    ruaj kandidatin më të mirë që kalon validimin
```

Rafinimi i dritareve kohore, rivlerësimi i kolonave dhe bashkimi i prefikseve me sufikse mundësuan një përmirësim nga 108.847700895 në 107.787689231 ditë. Në itinerarin fitues u ndryshuan gjashtë transferime të orientuara. Objekti 19 arrihet rreth 0.9211 ditë më herët sesa në itinerarin referues.

### Rezultatet

| Treguesi | Vlera |
|:--|--:|
| Rekordi referues [ditë] | 108.847700895 |
| Rekordi përfundimtar [ditë] | **107.787689231** |
| Përmirësimi [ditë] | 1.060012 |
| Koha e fluturimit [ditë] | 100.291993 |
| Pritja dhe vonesa fillestare [ditë] | 7.495697 |
| Përjashtimet sipas evaluatorit | 5/5 |
| Δv maksimal sipas evaluatorit [m/s] | 599.999970001 |

![Historia e optimizimit Easy](plots/easy_convergence.png)

*Figura 1. Historia e optimizimit Easy.*

![Shpërndarja e Δv për Easy](plots/easy_delta_v.png)

*Figura 2. Shpërndarja e Δv për Easy.*

![Orbitat dhe renditja e vizitave Easy](plots/easy_orbits_3d.png)

*Figura 3. Orbitat dhe renditja e vizitave Easy.*

Kërkimet e përfunduara për afatet 101.653, 105 dhe 107.5 ditë nuk gjetën bashkim të realizueshëm në bankat e përdorura. Kjo nuk përjashton ekzistencën e zgjidhjeve më të mira në hapësirën e vazhdueshme të kohëve. Në një fazë të rafinimit, u konstatuan tetë dallime numerike mbi 0.0002 m/s ndërmjet llogaritjeve native dhe PyKEP; të gjitha 15,167 rreshtat e atij feedback-u u rivlerësuan me evaluatorin origjinal para ripërdorimit. Shih edhe kufizimin e kontrollit numerik alternativ në [seksionin e validimit](#validimi).

**Kodi dhe dokumentimi:** [`easy_subset_composition/`](algorithms/core/easy_subset_composition/README.md) · [`fragment_join.py`](algorithms/core/easy_subset_composition/fragment_join.py) · [`window_calendar.py`](algorithms/core/easy_subset_composition/window_calendar.py) · [`SUMMARY.md`](algorithms/core/easy_subset_composition/SUMMARY.md) · [Validimi i rekordit](algorithms/core/easy_subset_composition/final/official-validation.json).
---

<a name="medium"></a>
## Analizë e optimizimit – Rasti Medium

### Dekompozimi orbital

Medium përmban 121 objekte në shtresën e jashtme dhe tri grupe të brendshme me nga 20 objekte. Kufiri minimal i kalimit ndërmjet shtresave është 282.860160 m/s, ndërsa ndërmjet grupeve të ndryshme të brendshme është 1552.989682 m/s. Si në Easy, buxheti i pesë përjashtimeve imponon që çdo grup i brendshëm të vizitohet në një bllok. Kur të dy skajet janë në grupet e brendshme, katër kalime ndërmjet shtresave lënë një përjashtim të lirë për një transferim tjetër.

### Nga ndërthurja e listave te ndarjet e përbashkëta

Në fazat fillestare u përdorën ndërthurja e listave të renditura (*ordered interleavings*), kërkimi me fronte dhe optimizimi i nënbashkësive. Në ndërthurjen e $k$ listave, gjendja përmban numrin e elementeve të konsumuara nga secila listë, listën e fundit dhe përjashtimet e përdorura.

Metoda fituese përdor një graf të orientuar aciklik (DAG) të bashkësive të objekteve të jashtme të përfunduara dhe statusit të vizitës së grupit të mesëm të brendshëm. Për një kalim nga bashkësia $S$ te $T\supset S$, programimi dinamik viziton në çfarëdo renditjeje të realizueshme objektet e diferencës $T\setminus S$. Ai eksporton etiketat më të hershme për çdo objekt të fundit dhe buxhet të përdorur, jo vetëm rezultatin më të shpejtë të izoluar të grupit.

```text
DAG ← bashkësitë e prefikseve dhe ndarjet nga renditjet kandidate
L ← etiketat fillestare (bashkësia, statusi i grupit, endpoint, buxheti)
për çdo nyje S në rend topologjik:
    për çdo hark S → T:
        U ← T \ S
        W ← programimi dinamik i saktë i nënbashkësive të U
             duke përdorur etiketat hyrëse të S
        për çdo etiketë përfundimtare të W:
            nëse mbërritja përmirëson etiketën në T:
                ruaj mbërritjen dhe dëshminë e rikonstruktimit
rikonstrukto itinerarin e plotë dhe kryej validimin strikt
```

Përfitimi kryesor është se ndarjet, endpoint-et, koha e vizitës së grupit të mesëm dhe përjashtimi i lirë optimizohen së bashku. Një relaksim i prapmë përdoret për të eliminuar gjendjet që nuk mund të plotësojnë afatin brenda modelit të bankës.

### Rezultatet e kërkimit fitues

| Treguesi | Vlera |
|:--|--:|
| Zgjidhja referuese para fushatës [ditë] | 153.293932865 |
| Rekordi përfundimtar [ditë] | **146.730489028** |
| Përmirësimi [ditë] | 6.563444 |
| Transferime të ndryshuara | 86/180 |
| Gjendje të shqyrtuara në kërkimin fitues | 54,744,464 |
| Kërkime në profilet e transferimeve | 587,835,216 |
| Koha e kërkimit fitues në CPU [s] | 143.92 |
| Koha e fluturimit [ditë] | 138.204735 |
| Pritja dhe vonesa fillestare [ditë] | 8.525754 |
| Përjashtimet | 5/5 |
| Δv maksimal [m/s] | 599.776343081 |

Hyrja në grupin e mesëm të brendshëm ndodh në ditën 61.275625, kundrejt ditës 68.185534 në zgjidhjen referuese. Ky përmirësim i sinkronizimit ndihmoi në shkurtimin e itinerarit të plotë. Banka fituese e CPU-së përmbante 10,604,777 ngjarje në 9,367 profile të çifteve të orientuara dhe klasave të transferimit.

| Faza e fushatës së fundit | Kohëzgjatja [ditë] |
|:--|--:|
| Zgjidhja referuese | 153.293932865 |
| Rank frontier | 152.986562500 |
| Kandidati i parë i përmirësuar nga DP e nënbashkësive | 150.038743204 |
| Rezultati më i mirë i pilotit | 148.677302118 |
| Kandidati nën pragun e vendit të tretë të listës referuese | 147.893667540 |
| Ndarja fikse | 147.419623940 |
| Ndarja e përbashkët (DAG) | **146.730489028** |

![Historia e optimizimit Medium](plots/medium_convergence.png)

*Figura 4. Historia e optimizimit Medium.*

![Shpërndarja e Δv për Medium](plots/medium_delta_v.png)

*Figura 5. Shpërndarja e Δv për Medium.*

![Orbitat dhe renditja e vizitave Medium](plots/medium_orbits_3d.png)

*Figura 6. Orbitat dhe renditja e vizitave Medium.*

Kërkimet për afatin 146.402 ditë nuk prodhuan zgjidhje të plotë në modelet e testuara. Kërkimet e dritareve me renditje fikse bënë 435,793 thirrje të Lambert-it në 84 dritare të nominuara pa gjetur ngjarje të re të pranueshme. Përmirësimi vendimtar erdhi nga ndryshimi i përbashkët i renditjes dhe i pikave të kalimit ndërmjet shtresave.

**Kodi dhe dokumentimi:** [`medium_ordered_merge/`](algorithms/core/medium_ordered_merge/README.md) · [`campaign.py`](algorithms/core/medium_ordered_merge/campaign.py) · [Përmbledhja e fushatës](algorithms/core/medium_ordered_merge/final/SUMMARY.md) · [Validimi i rekordit](algorithms/core/medium_ordered_merge/final/official-validation.json).
---

<a name="hard"></a>
## Analizë e optimizimit – Rasti Hard

### Struktura orbitale dhe kufizimi i hapësirës së kërkimit

Instanca Hard përmban 601 objekte në shtresën e jashtme dhe tri grupe të brendshme me nga 150 objekte. Në shtresën e jashtme, dy korridore inklinacioni lidhin grupet e dendura. Kufiri minimal fizik për një transferim ndërmjet shtresave është 282.7943 m/s; kufijtë ndërmjet çifteve të grupeve të brendshme janë 1551.7381, 2259.4305 dhe 1551.8641 m/s. Prandaj transferimet direkte ndërmjet grupeve të brendshme nuk lejohen. Një itinerar me katër kalime ndërmjet shtresave ka edhe një përjashtim të lirë.

### Algoritmet dhe përmirësimi i itinerarit

Enumerimi i plotë dhe DP-ja globale janë të papërballueshme për 1051 objekte. Ndërtuesi përdor dritare Lambert të matura, horizont kohor rrëshqitës dhe përzgjedhje të kandidatëve sipas fazës orbitale. Në korridoret e rralla përdor breza inklinacioni dhe beam search me mbivendosje: gjendja mban mbulimin, objektin e fundit dhe kohën më të hershme të gatishmërisë. Kërkimi adaptiv mban edhe informacionin për përjashtimet. Rindërtimi rajonal ndryshon renditjen dhe kohët e segmenteve problematike. Optimizimi përfundimtar Joint Clock rafinon bashkërisht kohët e nisjes dhe kohëzgjatjet në dritare të mbivendosura, duke ruajtur renditjen e itinerarit.

```text
grupo objektet sipas shtresës dhe inklinacionit
ndërto itinerarin me beam search në korridore dhe përzgjedhje sipas fazës
përzgjidh segmentet me potencial për përmirësim
rindërto renditjen rajonale dhe kontrollo kronologjinë
për çdo dritare të mbivendosur të itinerarit:
    rafino së bashku nisjet dhe kohëzgjatjet
    kontrollo kufijtë fizikë dhe kohorë
ruaj vetëm zgjidhjet e realizueshme të verifikuara
```

Në linjën historike që çoi te rekordi, rindërtimi sipas fazës dhe riparimi rajonal u pasuan nga një rafinim i kohëve me dritare prej 18 transferimesh dhe mbivendosje prej tri transferimesh. Këto janë parametra të dokumentuar të atij eksperimenti, jo një garanci e optimumit. Rekordi i hershëm 313.8827826751339 ditë kalonte tolerancën e evaluatorit ESA, por kishte mbivendosje numerike nën një mikrosekondë. Skedari aktual prej 313.8827827412741 ditësh kalon edhe kontrollin strikt pa mbivendosje.

### Vlerësimi i rezultateve

| Treguesi | Vlera |
|:--|--:|
| Milestone-i i parë i dokumentuar [ditë] | 528.250500 |
| Rezultati përfundimtar [ditë] | **313.882782741** |
| Përmirësimi relativ | 40.58% |
| Koha e fluturimit [ditë] | 297.706962 |
| Pritja dhe vonesa fillestare [ditë] | 16.175821 |
| Përjashtimet | 5/5 |
| Δv maksimal [m/s] | 599.999988001 |

![Historia e optimizimit Hard](plots/hard_convergence.png)

*Figura 7. Historia e optimizimit Hard.*

![Shpërndarja e Δv për Hard](plots/hard_delta_v.png)

*Figura 8. Shpërndarja e Δv për Hard.*

![Orbitat dhe renditja e vizitave Hard](plots/hard_orbits_3d.png)

*Figura 9. Orbitat dhe renditja e vizitave Hard.*

**Dokumentimi i solver-it:** [`hard_solver/README.md`](algorithms/core/hard_solver/README.md). Kodi [`solver.py`](algorithms/core/hard_solver/solver.py), [`repair.py`](algorithms/core/hard_solver/repair.py) dhe [`terminal.py`](algorithms/core/hard_solver/terminal.py) përmban metodat e kërkimit. Opsioni 5 i menysë ekzekuton rafinimin Joint Clock nga zgjidhja aktuale, me buxhet të kufizuar.
---

<a name="rezultatet"></a>
## Analiza krahasuese e rezultateve

### Përmirësimi i kohëzgjatjes

| Instanca | Milestone-i i parë i dokumentuar [ditë] | Rezultati final [ditë] | Ditë të kursyera | Reduktimi |
|:--|--:|--:|--:|--:|
| Easy | 116.117000 | 107.787689 | 8.329311 | 7.17% |
| Medium | 200.891561 | 146.730489 | 54.161072 | 26.96% |
| Hard | 528.250500 | 313.882783 | 214.367717 | 40.58% |

Reduktimi relativ llogaritet me $100(T_{ref}-T_{final})/T_{ref}$. Pikat historike janë milestone të dokumentuara, jo iteracione me intervale të barabarta kohore; jo të gjitha kanë kaluar auditin strikt të versionit përfundimtar. Të dhënat e grafikëve gjenden në [`convergence_milestones.csv`](plots/convergence_milestones.csv).

### Progresi dhe përbërja kohore e misionit

![Progresi i misioneve](plots/mission_progress.png)

*Figura 10. Progresi i misioneve.*

Grafiku paraqet epokën e mbërritjes në funksion të përqindjes së objekteve të vizituara. Ai tregon ndryshimet në ritmin e vizitave përgjatë itinerarit; nuk është grafik i kohës së ekzekutimit të algoritmit.

![Koha e fluturimit dhe pritjes](plots/mission_time_breakdown.png)

*Figura 11. Koha e fluturimit dhe pritjes.*

Pritja është një variabël e dobishme në optimizim: një nisje pak më e vonshme mund të mundësojë një transferim me Δv më të ulët ose një kombinim më të mirë të transferimeve vijuese.

### Ekzekutimi demonstrues i algoritmeve

Në testin lokal të menysë finale, të tre algoritmet përfunduan me kod daljeje 0 dhe ruajtën rekordin fillestar strikt. Asnjë përmirësim i ri nuk u raportua.

| Instanca | Algoritmi demonstrues | Buxheti i kërkimit [s] | Koha reale me përgatitje [s] | Puna e raportuar |
|:--|:--|--:|--:|:--|
| Easy | Timed Subset Composition | 5 | 15.599 | 228 ngjarje, 420/431 etiketa, 82 642 lookup-e, 8 bashkime të realizueshme |
| Medium | Joint Partition Grid | 5 | 91.899 | 895 ngjarje të matura, 431 rreshta të mbajtur në atlas, 1 detyrë ndarjeje, 170 gjendje |
| Hard | Joint Clock Refinement | 20 | 15.872 | Rafinim i kufizuar; numri i gjendjeve nuk u raportua |

Këto janë matje të një ekzekutimi konkret, jo benchmark i krahasueshëm i tri instancave. Për Medium kërkimi i raportuar ishte 0.966 s, ndërsa koha totale përfshiu përgatitjen dhe ngarkesën e ekzekutimit. Meqë bankat demonstrative për Easy dhe Medium ndërtohen rreth itinerarit aktual, ato nuk përfaqësojnë gjithë hapësirën e kërkimit historik.

### Krahasimi orientues me leaderboard-in

Në listën referuese të përdorur gjatë kërkimeve, rezultati 107.787689 i Easy do të renditej i katërti dhe rezultati 146.730489 i Medium do të renditej i treti. Pragjet referuese për Easy (vendi i tretë: 101.653 ditë) dhe Medium (vendi i parë: 146.402 ditë) nuk u arritën. Ky është krahasim me një listë të furnizuar gjatë projektit, jo konfirmim i renditjes aktuale, dorëzimit zyrtar ose pranimit nga leaderboard-i i ESA-së. Nuk deklarohet pozicion i Hard pa të dhëna krahasuese.
---

<a name="gpu"></a>
## Paralelizimi dhe performanca CPU/GPU

Gjenerimi i kandidatëve të transferimit mund të paralelizohet sepse shumë kombinime të çifteve, epokave dhe kohëve të fluturimit vlerësohen në mënyrë të pavarur. GPU-të përdoren për filtrimin gjeometrik dhe provat numerike të Lambert-it; profilet e kompaktuara përdoren më pas në kërkimin kombinatorik. Kërkimet fituese përfundimtare të Easy dhe Medium përdorën bankat dhe llogaritjet lokale në CPU; eksperimentet e GPU-së përfaqësojnë punë të veçantë të gjenerimit dhe matjes së performancës.

### Krahasimi i përputhur i filtrimit gjeometrik

| Instanca | Kombinime | CPU [ms] | GPU [ms] | Përshpejtimi |
|:--|--:|--:|--:|--:|
| Easy | 536,250 | 74.071 | 56.501 | 1.311× |
| Medium | 536,250 | 70.326 | 55.872 | 1.259× |

![CPU kundrejt GPU për filtrimin gjeometrik](plots/cpu_gpu_screening.png)

*Figura 12. CPU kundrejt GPU për filtrimin gjeometrik.*

Këto matje krahasojnë të njëjtën ngarkesë të filtrimit, jo tërë zgjidhësin Lambert ose algoritmin KTTSP.

### Eksperimentet e gjenerimit të transferimeve

| Fushata | Prova të përafërta Lambert | Koha më e gjatë e një GPU-je [s] |
|:--|--:|--:|
| Easy global | 909,659,155 | 220.794 |
| Medium pilot | 152,678,124 | 36.169 |

![Performanca e provave Lambert](plots/gpu_lambert_throughput.png)

*Figura 13. Performanca e provave Lambert.*

Numri i provave përfshin rastet numerikisht të pazgjidhura. Në fushatën globale Easy, rrjeti i trashë përdorte interval 45 minuta, me rafinim të zgjedhur në 22.5 minuta dhe kohë maksimale të mostruar të fluturimit 12 ditë. Këto janë parametra eksperimentalë, jo kufizime të reja të problemit ESA.

### Benchmark numerik në dy NVIDIA Tesla T4 — 7 dhjetor 2026

| Treguesi | GPU 0 | GPU 1 |
|:--|--:|--:|
| Vlerësime | 2,621,440 | 2,621,440 |
| Koha e pajisjes [s] | 1.923231 | 1.941613 |
| Vlerësime/s | 1,363,040 | 1,350,135 |
| Raste të mostrës së kontrollit | 960 | 960 |
| Mospërputhje në numrin e degëve | 0 | 0 |
| Gabimi maksimal i raportuar në Δv [m/s] | $1.54\times10^{-9}$ | $1.54\times10^{-9}$ |

![Benchmark numerik Lambert në dy GPU](plots/gpu_lambert_dec7_benchmark.png)

*Figura 14. Benchmark numerik Lambert në dy GPU.*

Shuma e normave individuale të dy pajisjeve është rreth **2.713 milionë vlerësime/s**. U kryen gjithsej 5,242,880 vlerësime dhe koha totale, përfshirë kompilimin, ishte 10.226741 s. Nëse përdoret kjo kohë totale, norma fund-më-fund e këtij benchmark-u është rreth 0.513 milionë vlerësime/s. Nuk raportohet përshpejtim Lambert ndaj CPU-së pa një matje identike në CPU. Gabimi i mostrës nuk garanton saktësinë e çdo transferimi të mundshëm.

Burimet e matjeve: [`gpu_benchmark_measurements.csv`](plots/gpu_benchmark_measurements.csv) dhe [`benchmark.json`](algorithms/core/medium_ordered_merge/kaggle-benchmark-results/benchmark.json). Punët e reja private të prodhimit në GPU mbetën në radhë pa rezultate; nuk u atribuohen rekorde të reja.
---

<a name="vizualizimet"></a>
## Vizualizimet orbitale 3D

Vizualizimet statike dhe interaktive llogarisin pozicionet e objekteve në epokat e takimeve nga elementet Kepleriane dhe oraret e ruajtura. Ngjyra paraqet kohën e vizitës. Në instancat e mëdha, një nënbashkësi e orbitave vizatohet për lexueshmëri, ndërsa shënuesit e takimeve përfshijnë të gjitha objektet e vizituara.

| Instanca | Figura statike | Vizualizimi interaktiv |
|:--|:--|:--|
| Easy | [PNG](plots/easy_orbits_3d.png) | [HTML](plots/easy_orbits_3d.html) |
| Medium | [PNG](plots/medium_orbits_3d.png) | [HTML](plots/medium_orbits_3d.html) |
| Hard | [PNG](plots/hard_orbits_3d.png) | [HTML](plots/hard_orbits_3d.html) |

Për HTML-të, shkarkoni skedarin dhe hapeni në shfletues. Mund të rrotulloni modelin, të zmadhoni, të inspektoni objektet dhe të animoni progresin e misionit me kontrollet Play, Pause, Reset dhe slider-in kohor. Plotly është i integruar në HTML dhe mund të përdoret offline.

**Shënim fizik:** vijat e ndërprera lidhin skematikisht pozicionet e vizitave; ato nuk janë trajektoret e propagimit të mjetit hapësinor ndërmjet takimeve. Animacioni paraqet progresin e takimeve të planifikuara, jo lëvizjen e vazhdueshme në trajektoret Lambert.
---

<a name="validimi"></a>
## Validimi dhe korrektësia

Çdo zgjidhje përfundimtare vlerësohet me evaluatorin origjinal dhe kontrollin shtesë strikt të projektit, duke verifikuar permutacionin, kufijtë kohorë, kronologjinë në floating-point dhe Decimal, kostot Δv dhe numrin e përjashtimeve.

| Instanca | Vektori i fitness-it | Përjashtime | Δv max [m/s] |
|:--|:--|--:|--:|
| Easy | `[107.78768923052952, 0, 0, 0, 0]` | 5/5 | 599.999970001 |
| Medium | `[146.73048902827972, 0, 0, 0, 0]` | 5/5 | 599.776343081 |
| Hard | `[313.8827827412741, 0, 0, 0, 0]` | 5/5 | 599.999988001 |

Të tre skedarët e paketuar kaluan `esa_valid` dhe `strict_valid` në ekzekutimin lokal. Vektorët me zero për penalitetet dëshmojnë përputhjen me kriteret e evaluatorit të përdorur, jo optimalitet global.

**Kufizim i kontrollit fizik alternativ:** një implementim numerik i veçantë, jo evaluatori zyrtar, raportoi për të njëjtin skedar Easy shtatë përjashtime në vend të pesë, me dallime në transferimet `22 → 13` dhe `45 → 28`. Shkaku i këtij dallimi nuk është pajtuar ende me evaluatorin origjinal. Prandaj 107.787689 ditë raportohet si rezultat i vlefshëm sipas evaluatorit ESA të përdorur në projekt; nuk pretendohet se është verifikuar në mënyrë të pavarur nga një zgjidhës alternativ Lambert. Ky dallim kërkon hetim të mëtejshëm të degëve dhe konventave numerike, pa ndryshuar evaluatorin origjinal.

```bash
python -B main.py --instance all --mode validate --require-strict
```

SHA-256 i gjeneruar gjatë validimit mund të përdoret për të identifikuar saktësisht versionin e secilit skedar. Skedarët burimorë të rezultateve janë [`solutions/easy.json`](solutions/easy.json), [`solutions/medium.json`](solutions/medium.json) dhe [`solutions/hard.json`](solutions/hard.json).
---

<a name="perfundimet"></a>
## Riprodhueshmëria, kufizimet dhe përfundimet

### Riprodhueshmëria

Duhet dalluar ndërmjet tri niveleve: (1) rivlerësimi i një zgjidhjeje të ruajtur, (2) ekzekutimi demonstrues i algoritmit mbi një bankë të kufizuar dhe (3) rizbulimi i rekordit përmes gjithë fushatës historike. Niveli i parë është verifikuar në WSL dhe dokumentimi ekzistues raporton riprodhim edhe në një mjedis Conda të krijuar rishtazi. Për nivelin e tretë, dokumentimi i eksperimenteve përmban argumentet, checkpoint-et dhe përshkrimet e bankave; përfundimi varet nga disponueshmëria e hyrjeve të mëdha, varësitë dhe buxheti llogaritës. Koha e ekzekutimit mund të ndryshojë sipas platformës dhe ngarkesës paralele.

### Kufizimet

- Realizueshmëria kohore nuk është e garantuar nga afërsia gjeometrike.
- Bankat e ngjarjeve përfshijnë një numër të fundmë dritaresh, degësh dhe epokash të mostruara; mund të mungojnë transferime të realizueshme.
- Beam search dhe DAG-u i ndarjeve kufizojnë hapësirën e kërkimit; një kërkim i saktë brenda kësaj hapësire nuk është provë e optimumit të vazhdueshëm global.
- Optimizimi i vazhdueshëm mund të përfundojë në minimum lokal ose kandidat të parealizueshëm.
- Dallimet ndërmjet implementimeve numerike kërkojnë rivlerësim të pavarur; kontrolli zyrtar dhe kontrolli alternativ për Easy nuk janë pajtuar plotësisht.
- Krahasimet GPU vlejnë vetëm për ngarkesat e matura; nuk demonstrojnë përshpejtim të plotë të optimizimit KTTSP.

### Përfundime

Rezultatet ilustrojnë rëndësinë e shfrytëzimit të strukturës së problemit përpara zgjerimit të kërkimit. Në Easy, kontraktimi i grupeve të brendshme dhe bashkimi i nënbashkësive komplementare integruan më mirë kufizimet orbitale dhe kohore. Në Medium, optimizimi i përbashkët i ndarjeve, endpoint-eve dhe epokave të kalimeve mundësoi përmirësimin më të madh të fushatës së fundit. Në Hard, dekompozimi dhe kërkimi i kufizuar bënë të mundur trajtimin e një itinerari me më shumë se një mijë objekte.

Projekti demonstron se kombinimi i filtrimit fizik, strukturave të përshtatshme të të dhënave, programimit dinamik dhe kërkimit heuristik mund të japë zgjidhje konkurruese sipas kriterit të evaluatorit, edhe kur kërkimi global është llogaritësisht i papërballueshëm. Zhvillimet e mëtejshme mund të synojnë mostrimin adaptiv të dritareve, bankat persistente, profile më të pasura, kontrollin e degëve Lambert dhe paralelizimin e kërkimit, si dhe vizualizimin e trajektoreve fizike të transferimit.
---

<a name="referencat"></a>
## Referencat dhe mirënjohjet

- European Space Agency (ESA), *Space Optimisation Competition 4 (SpOC-4)* — përkufizimi i problemit KTTSP, instancat orbitale dhe evaluatorët e shpërndarë me sfidën.
- [PyKEP](https://github.com/esa/pykep) — bibliotekë e mekanikës orbitale dhe optimizimit të trajektoreve.
- [PyGMO](https://esa.github.io/pygmo2/) — bibliotekë për optimizimin global.
- [SciPy](https://scipy.org/), [NumPy](https://numpy.org/) — llogaritje shkencore dhe optimizim numerik.
- [NetworkX](https://networkx.org/) — analiza e strukturave të grafeve.
- [Matplotlib](https://matplotlib.org/), [Plotly](https://plotly.com/python/) — vizualizimi i të dhënave dhe orbitave.
- Dokumentimi teknik i projektit: [Easy](algorithms/core/easy_subset_composition/README.md), [Medium](algorithms/core/medium_ordered_merge/README.md), [Hard](algorithms/core/hard_solver/README.md) dhe [launcher-i](algorithms/core/docs/LAUNCHER.md).

Përkufizimet, të dhënat dhe evaluatorët origjinalë të ESA-së janë baza e këtij projekti. Gjatë zhvillimit dhe dokumentimit është përdorur edhe asistencë nga mjete të inteligjencës artificiale. Rezultatet e raportuara dallojnë matjet e ekzekutuara, kandidatët e refuzuar dhe kufizimet e metodave; rekordet përfundimtare janë kontrolluar me evaluatorin origjinal të projektit.
