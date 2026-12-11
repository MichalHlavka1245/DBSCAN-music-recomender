# %% [markdown]
# # Spotify odporúčač: roje podobných skladieb (DBSCAN)
#
# Čo tento skript robí:
# 1. stiahne dataset skladieb zo Spotify (len pri prvom spustení) a uloží ho do priečinka `data/`,
# 2. otvorí okno, kde pri 7 parametroch vyberieš z menu, napr. nezáleží / nízka / stredná / vysoká,
# 3. po stlačení tlačidla nájde algoritmom DBSCAN roje podobných skladieb,
# 4. odporučí 5 žánrov a 10 skladieb a nakreslí roje aj so šumom (mapa PCA + paralelné súradnice).
#
# Potrebuješ Python 3, pandas a scikit-learn (`pip install pandas scikit-learn matplotlib`).
# Okno robí knižnica tkinter, ktorá je súčasťou Pythonu. (V Google Colab sa okno neotvorí.)
# Spustenie z terminálu: `python main.py`

# %%
# =====================================================================
#  NASTAVENIA – TOTO MÔŽEŠ MENIŤ
# =====================================================================
KANDIDATOV = 3000     # koľko skladieb najbližších tvojmu výberu pošleme do DBSCAN
MIN_SAMPLES = 10      # koľko susedov musí mať skladba, aby bola „jadrom“ roja

# %%
# =====================================================================
#  NAČÍTANIE DÁT – tu netreba nič meniť
# =====================================================================
import tkinter as tk
import urllib.request
from pathlib import Path
from tkinter import ttk

import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

PRIECINOK = Path("data")
ZDROJ = "Spotify Tracks Dataset (Hugging Face, maharshipandya), licencia BSD"


def stiahni(url, nazov):
    """Stiahne súbor z internetu raz a uloží ho do data/. Nabudúce použije uložený."""
    PRIECINOK.mkdir(exist_ok=True)
    subor = PRIECINOK / nazov
    if not subor.exists():
        print(f"Sťahujem {nazov} ...")
        urllib.request.urlretrieve(url, subor)
    return subor


subor = stiahni("https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset"
                "/resolve/main/dataset.csv", "spotify.csv")                # asi 20 MB
df = pd.read_csv(subor).drop(columns="Unnamed: 0")   # prvý stĺpec je len poradové číslo riadku
print(f"Dataset načítaný: {len(df)} riadkov   |   zdroj: {ZDROJ}")

# %%
# =====================================================================
#  A. PARAMETRE A ÚROVNE
# =====================================================================
# stĺpec v tabuľke: popis pre človeka
PARAMETRE = {
    "popularity":       "popularita (0–100)",
    "duration_ms":      "dĺžka skladby",
    "danceability":     "tanečnosť (0–1)",
    "energy":           "energia (0–1)",
    "loudness":         "hlasitosť (dB)",
    "instrumentalness": "inštrumentálnosť (1 = bez spevu)",
    "tempo":            "tempo (BPM)",
}
P = list(PARAMETRE)
KRATKO = {"popularity": "popul.", "duration_ms": "dĺžka", "danceability": "tanec",   # do tabuľky
          "energy": "energia", "loudness": "hlasit.", "instrumentalness": "inštr.", "tempo": "tempo"}

# Možnosti v rozbaľovacom menu – gramaticky v rode podľa parametra:
#   ženský rod (tá popularita, dĺžka, tanečnosť, energia, hlasitosť, inštrumentálnosť): nízka, stredná, vysoká
#   stredný rod (to tempo): nízke, stredné, vysoké
#   pri dĺžke sa nehovorí „nízka/vysoká“, ale „krátka/dlhá“.
# Poradie je vždy: nezáleží, najnižšia tretina, prostredná tretina, najvyššia tretina.
TVARY = {
    "popularity":       ["nezáleží", "nízka", "stredná", "vysoká"],
    "duration_ms":      ["nezáleží", "krátka", "stredná", "dlhá"],
    "danceability":     ["nezáleží", "nízka", "stredná", "vysoká"],
    "energy":           ["nezáleží", "nízka", "stredná", "vysoká"],
    "loudness":         ["nezáleží", "nízka", "stredná", "vysoká"],
    "instrumentalness": ["nezáleží", "nízka", "stredná", "vysoká"],
    "tempo":            ["nezáleží", "nízke", "stredné", "vysoké"],
}
# Vnútorné názvy úrovní, s ktorými počíta program (rovnaké poradie ako v TVARY).
UROVNE = [None, "nízke", "stredné", "vysoké"]

# Každá úroveň = jedna tretina skladieb zoradených podľa parametra:
#   nízke = najnižšia tretina, stredné = prostredná, vysoké = najvyššia.
# Percentil hovorí, koľko percent skladieb má menšiu hodnotu (0 = najmenšia, 1 = najväčšia).
# Za „ideál“ berieme stred tretiny: 1/6, 1/2 a 5/6.
TRETINA = {"nízke": (0, 1 / 3), "stredné": (1 / 3, 2 / 3), "vysoké": (2 / 3, 1)}
CIELOVY_PERCENTIL = {"nízke": 1 / 6, "stredné": 1 / 2, "vysoké": 5 / 6}

# Tá istá skladba (track_id) je v dátach viackrát – raz pod každým žánrom. Necháme ju raz.
skladby = df.dropna(subset=P + ["track_name", "artists"]).drop_duplicates("track_id").reset_index(drop=True)

# Parametre majú úplne iné jednotky (ms, dB, BPM, 0–1). Prevedieme ich na percentily 0–1,
# aby každý parameter vážil rovnako a extrémne hodnoty (skladba na 80 minút) nič nepokazili.
perc = skladby[P].rank(pct=True)


def pekne(stlpec, x):
    """Hodnotu parametra vypíše v jednotkách, ktorým človek rozumie."""
    if stlpec == "duration_ms":
        sekundy = int(round(x / 1000))
        return f"{sekundy // 60}:{sekundy % 60:02d} min"
    if stlpec == "loudness":
        return f"{x:.1f} dB"
    if stlpec in ("tempo", "popularity"):
        return f"{x:.0f}" + (" BPM" if stlpec == "tempo" else "")
    if stlpec == "instrumentalness":
        return f"{x:.3f}"
    return f"{x:.2f}"


def rozsah(stlpec, uroven):
    """Aké hodnoty znamená napr. „vysoké tempo“ v tomto datasete."""
    if uroven is None:                                        # nezáleží
        return ""
    dolna, horna = df[stlpec].quantile([1 / 3, 2 / 3])      # hranice tretín
    if uroven == "nízke":
        return f"do {pekne(stlpec, dolna)}"
    if uroven == "stredné":
        return f"{pekne(stlpec, dolna)} až {pekne(stlpec, horna)}"
    return f"nad {pekne(stlpec, horna)}"


def zanre(track_ids):
    """Koľko skladieb z daného zoznamu patrí ku každému žánru (aj duplikáty pod inými žánrami)."""
    return df.loc[df["track_id"].isin(track_ids), "track_genre"].value_counts()


# %%
# =====================================================================
#  B. DBSCAN A ODPORÚČANIE – vráti výsledky, ktoré okno zobrazí
# =====================================================================
def odporuc(volby):
    """volby = {stĺpec: úroveň}, napr. {"tempo": "vysoké"}. Vráti slovník s výsledkami alebo None."""
    # 1) Kandidáti: skladby najbližšie tvojmu výberu (vzdialenosť len vo vybraných parametroch).
    if volby:
        vybrane = list(volby)
        ciel = np.array([CIELOVY_PERCENTIL[volby[c]] for c in vybrane])
        vzdialenost = np.sqrt(((perc[vybrane].to_numpy() - ciel) ** 2).sum(axis=1))
        kandidati = np.argsort(vzdialenost)[:KANDIDATOV]
    else:                                   # nevybral nič -> najpopulárnejšie skladby
        kandidati = skladby["popularity"].to_numpy().argsort()[::-1][:KANDIDATOV]

    # 2) DBSCAN zhlukuje kandidátov podľa VŠETKÝCH 7 parametrov – tak nájde skupiny,
    #    ktoré znejú podobne aj v tom, na čom ti nezáležalo.
    #    eps = do akej vzdialenosti je iná skladba ešte sused.
    #    Skladby, ktoré nepatria do žiadneho roja, dostanú číslo -1 (šum).
    X_roj = perc.iloc[kandidati].to_numpy()

    # eps odhadneme z dát: vzdialenosť k MIN_SAMPLES-tému susedovi, polovica skladieb je bližšie.
    susedia = NearestNeighbors(n_neighbors=MIN_SAMPLES).fit(X_roj)
    eps = float(np.median(susedia.kneighbors(X_roj)[0][:, -1]))
    for _ in range(10):
        roje = DBSCAN(eps=eps, min_samples=MIN_SAMPLES).fit_predict(X_roj)
        if (roje >= 0).any():
            break
        eps *= 1.5            # všetko vyšlo ako šum -> zväčši okolie a skús znova

    kand = skladby.iloc[kandidati].copy()
    kand["roj"] = roje
    kand["poz"] = np.arange(len(kand))      # poradie v X_roj – podľa neho nájdeme bod v grafe

    # Pri koľkých vybraných parametroch skladba naozaj padne do zvolenej tretiny.
    kand["sedi"] = 0
    for c, uroven in volby.items():
        od, do = TRETINA[uroven]
        p = perc[c].iloc[kandidati].to_numpy()
        kand["sedi"] += (p > od) & (p <= do) if od > 0 else (p <= do)

    velkosti = kand.loc[kand["roj"] >= 0, "roj"].value_counts()      # od najväčšieho roja
    if velkosti.empty:
        return None

    # 3) Žánre: z najväčšieho roja; ak ich je menej ako 5, doberieme z ďalších rojov.
    poradie = list(velkosti.index)
    odporucane_zanre = []
    for cislo in poradie:
        for zaner in zanre(kand.loc[kand["roj"] == cislo, "track_id"]).index:
            if zaner not in odporucane_zanre and len(odporucane_zanre) < 5:
                odporucane_zanre.append(zaner)

    # 4) Skladby: najprv tie, ktoré spĺňajú najviac tvojich volieb, a z nich najpopulárnejšie.
    #    Každú len raz (rovnaký názov + interpret = tá istá pieseň) a najviac 2 od jedného interpreta.
    odporucane, od_interpreta, videne = [], {}, set()
    for cislo in poradie:
        roj = kand[kand["roj"] == cislo].sort_values(["sedi", "popularity"], ascending=False)
        for _, s in roj.iterrows():
            kluc = (s["track_name"].lower(), s["artists"].lower())
            if kluc in videne or od_interpreta.get(s["artists"], 0) >= 2:
                continue
            videne.add(kluc)
            od_interpreta[s["artists"]] = od_interpreta.get(s["artists"], 0) + 1
            odporucane.append(s)
            if len(odporucane) == 15:
                break
        if len(odporucane) == 15:
            break

    return {"X": X_roj, "roje": roje, "eps": eps, "velkosti": velkosti, "kand": kand,
            "zanre": odporucane_zanre, "skladby": pd.DataFrame(odporucane)}


# %%
# =====================================================================
#  C. GRAFY ROJOV – ako nakresliť 7 rozmerov
# =====================================================================
# Každá skladba je bod v 7-rozmernom priestore (7 parametrov). Na papier sa zmestia len 2 rozmery,
# preto ukážeme roje dvoma spôsobmi:
#
#  1) MAPA (PCA): PCA nájde 2 smery, v ktorých sa skladby od seba líšia najviac, a premietne
#     na ne všetky body – ako tieň 7D tvaru na stenu. Vidno, ktoré roje sú blízko seba a kde je šum.
#     Osi nemajú priamy význam (sú to zmesi parametrov), dôležité sú vzdialenosti a farby.
#
#  2) PARALELNÉ SÚRADNICE: každý parameter má vlastnú zvislú os, skladba je čiara, ktorá
#     ich spojí. Nič sa nestratí – funguje to pre 4, 7 aj 20 rozmerov. Hrubá čiara = typická
#     skladba roja (medián), tenké čiary = jednotlivé skladby, žltý pás = to, čo si vybral.
#
# Šum je sivý, každý roj má vlastnú farbu, odporúčané skladby sú zlaté.
# Bez sivej (tá je pre šum) a olivovej (mýlila by sa so zlatou farbou odporúčaných skladieb).
FARBY = [f for i, f in enumerate(colormaps["tab10"].colors) if i not in (7, 8)]
FARBA_SUM = "#a8a8a8"
FARBA_MENSIE = "#c7b9a6"          # keď je rojov viac ako farieb, menšie roje dostanú jednu farbu


def farba_roja(i):
    """i = poradie roja podľa veľkosti (0 = najväčší)."""
    return FARBY[i] if i < len(FARBY) else FARBA_MENSIE


def nakresli_mapu(ax, v):
    ax.clear()
    xy = PCA(n_components=2).fit_transform(v["X"])
    roje = v["roje"]

    sum_ = roje == -1
    ax.scatter(xy[sum_, 0], xy[sum_, 1], s=10, c=FARBA_SUM, marker="x", linewidths=0.7,
               label=f"šum ({sum_.sum()})")
    for i, (cislo, velkost) in enumerate(v["velkosti"].items()):
        m = roje == cislo
        popis = f"roj {cislo} ({velkost})" if i < len(FARBY) else ("menšie roje" if i == len(FARBY) else None)
        ax.scatter(xy[m, 0], xy[m, 1], s=9, color=farba_roja(i), alpha=0.75, label=popis)

    poz = v["skladby"]["poz"].to_numpy(dtype=int)
    ax.scatter(xy[poz, 0], xy[poz, 1], s=160, marker="*", c="gold", edgecolors="black",
               linewidths=0.8, zorder=5, label="odporúčané")
    ax.set_xlabel("PCA os 1")
    ax.set_ylabel("PCA os 2")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, markerscale=1.4)


def nakresli_paralelne(ax, v, volby):
    ax.clear()
    X, roje = v["X"], v["roje"]          # X sú percentily 0–1, stĺpce v poradí P
    osi = np.arange(len(P))
    nahoda = np.random.default_rng(0)

    def ciary(maska, farba, kolko, **styl):
        """Nakreslí najviac `kolko` náhodných skladieb z masky ako tenké čiary."""
        riadky = np.flatnonzero(maska)
        if len(riadky) > kolko:
            riadky = nahoda.choice(riadky, kolko, replace=False)
        for r in riadky:
            ax.plot(osi, X[r], color=farba, linewidth=0.6, **styl)

    # Tvoj výber: žltý pás v zvolenej tretine na danej osi
    for c, uroven in volby.items():
        od, do = TRETINA[uroven]
        j = P.index(c)
        ax.fill_between([j - 0.18, j + 0.18], od, do, color="#ffe066", alpha=0.6, zorder=0, linewidth=0)

    ciary(roje == -1, FARBA_SUM, 60, alpha=0.35, linestyle="--")
    ax.plot([], [], color=FARBA_SUM, linestyle="--", label=f"šum ({(roje == -1).sum()})")
    for i, cislo in enumerate(v["velkosti"].index):
        m = roje == cislo
        ciary(m, farba_roja(i), 40, alpha=0.15)
        if i < len(FARBY):          # typická skladba roja = medián po jednotlivých parametroch
            ax.plot(osi, np.median(X[m], axis=0), color=farba_roja(i), linewidth=2.8, marker="o",
                    markersize=4, label=f"roj {cislo} ({m.sum()})")

    poz = v["skladby"]["poz"].to_numpy(dtype=int)
    for k, r in enumerate(poz):
        ax.plot(osi, X[r], color="goldenrod", linewidth=1.3, alpha=0.9,
                label="odporúčané" if k == 0 else None, zorder=4)

    # Os y: percentil. Tretiny zodpovedajú možnostiam v menu.
    for h in (1 / 3, 2 / 3):
        ax.axhline(h, color="gray", linewidth=0.6, linestyle=":")
    ax.set_yticks([1 / 6, 1 / 2, 5 / 6], ["nízka", "stredná", "vysoká"])
    ax.set_ylim(0, 1)
    ax.set_xticks(osi, [KRATKO[c] for c in P])
    for j in osi:
        ax.axvline(j, color="black", linewidth=0.5)
    ax.set_xlim(-0.3, len(P) - 0.7)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)


# %%
# =====================================================================
#  D. OKNO – menu vľavo, graf vpravo, žánre a skladby v boxoch dole
# =====================================================================
def spusti_okno():
    okno = tk.Tk()
    okno.title("Spotify odporúčač (DBSCAN)")
    okno.columnconfigure(1, weight=1)
    okno.rowconfigure(2, weight=1)

    # --- Tvoj vkus: rozbaľovacie menu pre každý parameter ---
    vkus = ttk.LabelFrame(okno, text="Aké skladby máš rád?", padding=10)
    vkus.grid(row=0, column=0, sticky="nsew", padx=(10, 5), pady=(10, 5))

    menu = {}       # stĺpec -> rozbaľovacie menu
    for i, (stlpec, popis) in enumerate(PARAMETRE.items()):
        ttk.Label(vkus, text=popis).grid(row=i, column=0, sticky="w", padx=(0, 10), pady=3)
        vyber = ttk.Combobox(vkus, values=TVARY[stlpec], state="readonly", width=10)
        vyber.current(0)                                  # 0 = „nezáleží“
        vyber.grid(row=i, column=1, pady=3)
        info = ttk.Label(vkus, foreground="gray", width=20)   # čo úroveň znamená, napr. „nad 136 BPM“
        info.grid(row=i, column=2, sticky="w", padx=(10, 0))
        vyber.bind("<<ComboboxSelected>>",
                   lambda e, s=stlpec, v=vyber, l=info: l.config(text=rozsah(s, UROVNE[v.current()])))
        menu[stlpec] = vyber

    tlacidla = ttk.Frame(vkus)
    tlacidla.grid(row=len(PARAMETRE), column=0, columnspan=3, sticky="w", pady=(10, 0))

    # --- Grafy rojov: dve záložky ---
    ramec_graf = ttk.LabelFrame(okno, text="Roje skladieb (DBSCAN) – klikni na graf pre celú obrazovku", padding=5)
    ramec_graf.grid(row=0, column=1, sticky="nsew", padx=(5, 10), pady=(10, 5))
    zalozky = ttk.Notebook(ramec_graf)
    zalozky.pack(fill="both", expand=True)

    grafy = []      # (os grafu, plátno) pre každú záložku
    for nazov in ("Mapa (PCA 2D)", "Všetkých 7 parametrov (paralelné súradnice)"):
        karta = ttk.Frame(zalozky)
        zalozky.add(karta, text=nazov)
        obrazok = Figure(figsize=(6.6, 2.9), dpi=100, layout="constrained")
        platno = FigureCanvasTkAgg(obrazok, master=karta)
        platno.get_tk_widget().pack(fill="both", expand=True)
        grafy.append((obrazok.add_subplot(), platno))
    (ax_mapa, platno_mapa), (ax_par, platno_par) = grafy

    posledne = {}     # naposledy vypočítaný výsledok ("v") a výber ("volby") – na kreslenie vo fullscreene

    def na_celu_obrazovku(kresli):
        """Otvorí graf na celú obrazovku. Zavrie sa klávesom Esc alebo tlačidlom."""
        if not posledne:                      # ešte nič nevypočítal, nie je čo zväčšovať
            return
        v, volby = posledne["v"], posledne["volby"]
        cele = tk.Toplevel(okno)
        cele.title("Graf na celú obrazovku")
        cele.attributes("-fullscreen", True)

        horna_listu = ttk.Frame(cele, padding=5)
        horna_listu.pack(side="top", fill="x")
        ttk.Button(horna_listu, text="Zavrieť (Esc)", command=cele.destroy).pack(side="right")

        obrazok = Figure(dpi=100, layout="constrained")
        kresli(obrazok.add_subplot(), v, volby)
        platno = FigureCanvasTkAgg(obrazok, master=cele)
        platno.get_tk_widget().pack(fill="both", expand=True)
        platno.draw()

        cele.bind("<Escape>", lambda e: cele.destroy())
        cele.focus_force()                    # aby fungoval Esc hneď

    def pri_kliku(kresli):
        # reaguje len na ľavé tlačidlo myši
        return lambda udalost: na_celu_obrazovku(kresli) if udalost.button == 1 else None

    platno_mapa.mpl_connect("button_press_event",
                            pri_kliku(lambda ax, v, volby: nakresli_mapu(ax, v)))
    platno_par.mpl_connect("button_press_event",
                           pri_kliku(lambda ax, v, volby: nakresli_paralelne(ax, v, volby)))

    def kurzor_grafov(kurzor):
        """Ručička nad grafom = dá sa naň kliknúť."""
        for _, platno in grafy:
            platno.get_tk_widget().config(cursor=kurzor)

    def prazdny_graf():
        for ax, platno in grafy:
            ax.clear()
            ax.text(0.5, 0.5, "Tu sa zobrazia roje\npo stlačení „Odporuč mi hudbu“",
                    ha="center", va="center", color="gray", transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
            platno.draw()

    # --- 5 žánrov ako boxy ---
    ramec_zanre = ttk.LabelFrame(okno, text="5 žánrov pre teba", padding=8)
    ramec_zanre.grid(row=1, column=0, columnspan=2, sticky="ew", padx=10, pady=5)

    # --- 10 skladieb v tabuľke ---
    ramec_skladby = ttk.LabelFrame(okno, text="15 skladieb pre teba", padding=8)
    ramec_skladby.grid(row=2, column=0, columnspan=2, sticky="nsew", padx=10, pady=5)
    tabulka = ttk.Treeview(ramec_skladby, show="headings", height=10)
    tabulka.pack(fill="both", expand=True)

    stav = ttk.Label(okno, foreground="gray", padding=(10, 0, 10, 8), wraplength=1000)
    stav.grid(row=3, column=0, columnspan=2, sticky="w")

    def box(text, **farby):
        """Jeden box so žánrom (zelený) alebo prázdny zástupca rovnakej výšky."""
        tk.Label(ramec_zanre, text=text, font=("", 11, "bold"), padx=14, pady=6,
                 **farby).pack(side="left", padx=(0, 8))

    def vycisti():
        for w in ramec_zanre.winfo_children():
            w.destroy()
        box("Tu sa zobrazia žánre", fg="gray")
        posledne.clear()
        kurzor_grafov("")
        tabulka.delete(*tabulka.get_children())
        prazdny_graf()

    def ukaz_zanre(zoznam):
        for w in ramec_zanre.winfo_children():
            w.destroy()
        for i, zaner in enumerate(zoznam, 1):
            box(f"{i}.  {zaner}", bg="#1DB954", fg="white")

    def ukaz_skladby(tab, volby):
        # Stĺpce tabuľky: základ + hodnoty parametrov, ktoré si vybral
        stlpce = ["#", "Skladba", "Interpret", "Žáner", "Roj"] + [KRATKO[c] for c in volby]
        if volby:
            stlpce.append("Sedí")
        tabulka.configure(columns=stlpce)
        sirky = {"#": 35, "Skladba": 230, "Interpret": 170, "Žáner": 110, "Roj": 45, "Sedí": 55}
        for s in stlpce:
            tabulka.heading(s, text=s)
            tabulka.column(s, width=sirky.get(s, 80), stretch=s == "Skladba",
                           anchor="center" if s in ("#", "Roj", "Sedí") else "w")
        for i, (_, s) in enumerate(tab.iterrows(), 1):
            hodnoty = [i, s["track_name"], s["artists"], s["track_genre"], s["roj"]]
            hodnoty += [pekne(c, s[c]) for c in volby]
            if volby:
                hodnoty.append(f"{s['sedi']} z {len(volby)}")
            tabulka.insert("", "end", values=hodnoty)

    def odporuc_klik():
        # current() = poradové číslo vybranej možnosti v menu; 0 je „nezáleží“
        volby = {s: UROVNE[v.current()] for s, v in menu.items() if v.current() > 0}
        vycisti()
        stav.config(text="Hľadám roje podobných skladieb ...")
        okno.config(cursor="watch")
        okno.update()                     # nech sa text ukáže hneď, výpočet trvá pár sekúnd
        try:
            v = odporuc(volby)
            if v is None:
                stav.config(text="DBSCAN nenašiel žiadny roj. Skús iný výber alebo zmenši MIN_SAMPLES.")
                return
            ukaz_zanre(v["zanre"])
            ukaz_skladby(v["skladby"], volby)
            nakresli_mapu(ax_mapa, v)
            platno_mapa.draw()
            nakresli_paralelne(ax_par, v, volby)
            platno_par.draw()
            posledne.update(v=v, volby=volby)      # nech sa dá graf otvoriť na celú obrazovku
            kurzor_grafov("hand2")
            hlavny = v["velkosti"].index[0]
            zaciatok = f"Vybrané parametre: {len(volby)}" if volby else "Nič si nevybral – beriem najpopulárnejšie"
            stav.config(text=f"{zaciatok}  |  kandidátov: {len(v['roje'])}  |  eps = {v['eps']:.3f}"
                             f"  |  rojov: {len(v['velkosti'])}, šum: {(v['roje'] == -1).sum()}"
                             f"  |  žánre sú z roja {hlavny} ({v['velkosti'].iloc[0]} skladieb)")
        finally:
            okno.config(cursor="")

    def vynuluj():
        for v in menu.values():
            v.current(0)
            v.event_generate("<<ComboboxSelected>>")
        vycisti()
        stav.config(text="")

    ttk.Button(tlacidla, text="Odporuč mi hudbu", command=odporuc_klik).pack(side="left")
    ttk.Button(tlacidla, text="Vynulovať", command=vynuluj).pack(side="left", padx=(8, 0))

    vycisti()
    # Veľkosť okna zafixujeme, inak by ho tabulka s naťahovacími stĺpcami rozťahovala do šírky.
    okno.update_idletasks()
    okno.geometry(f"{max(okno.winfo_reqwidth(), 1250)}x{okno.winfo_reqheight() + 20}")
    stav.config(text="Vyber úrovne parametrov (alebo nechaj „nezáleží“) a stlač „Odporuč mi hudbu“.")
    okno.protocol("WM_DELETE_WINDOW", lambda: (okno.quit(), okno.destroy()))
    okno.mainloop()


if __name__ == "__main__":
    spusti_okno()