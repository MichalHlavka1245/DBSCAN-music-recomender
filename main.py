# %% [markdown]
# # Spotify odporúčač: roje podobných skladieb (DBSCAN)
#
# Čo tento skript robí:
# 1. stiahne dataset skladieb zo Spotify (len pri prvom spustení) a uloží ho do priečinka `data/`,
# 2. otvorí okno, kde pri 7 parametroch vyberieš z menu, napr. nezáleží / nízka / stredná / vysoká,
# 3. po stlačení tlačidla nájde algoritmom DBSCAN roje podobných skladieb,
# 4. odporučí 5 žánrov a 10 skladieb.
#
# Potrebuješ Python 3, pandas a scikit-learn (`pip install pandas scikit-learn`).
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
from sklearn.cluster import DBSCAN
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
KRATKO = {"popularity": "popul.", "duration_ms": "dĺžka", "danceability": "tanec",   # do výpisu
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
#  B. DBSCAN A ODPORÚČANIE – vráti text, ktorý sa ukáže v okne
# =====================================================================
def odporuc(volby):
    """volby = {stĺpec: úroveň}, napr. {"tempo": "vysoké"}. Vráti text s rojmi, žánrami a skladbami."""
    riadky = []
    vypis = riadky.append

    # 1) Kandidáti: skladby najbližšie tvojmu výberu (vzdialenosť len vo vybraných parametroch).
    if volby:
        vybrane = list(volby)
        ciel = np.array([CIELOVY_PERCENTIL[volby[c]] for c in vybrane])
        vzdialenost = np.sqrt(((perc[vybrane].to_numpy() - ciel) ** 2).sum(axis=1))
        kandidati = np.argsort(vzdialenost)[:KANDIDATOV]
        vypis(f"Počet vybraných parametrov: {len(vybrane)}. Beriem {KANDIDATOV} skladieb, ktoré im sedia najviac.")
    else:
        kandidati = skladby["popularity"].to_numpy().argsort()[::-1][:KANDIDATOV]
        vypis(f"Nevybral si nič, takže beriem {KANDIDATOV} najpopulárnejších skladieb.")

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

    # Pri koľkých vybraných parametroch skladba naozaj padne do zvolenej tretiny.
    kand["sedi"] = 0
    for c, uroven in volby.items():
        od, do = TRETINA[uroven]
        p = perc[c].iloc[kandidati].to_numpy()
        kand["sedi"] += (p > od) & (p <= do) if od > 0 else (p <= do)

    velkosti = kand.loc[kand["roj"] >= 0, "roj"].value_counts()      # od najväčšieho roja
    if velkosti.empty:
        vypis("DBSCAN nenašiel žiadny roj. Skús iný výber alebo zmenši MIN_SAMPLES.")
        return "\n".join(riadky)

    vypis(f"DBSCAN: eps = {eps:.3f}, min_samples = {MIN_SAMPLES}")
    vypis(f"Našiel som {len(velkosti)} roj(ov), mimo rojov (šum) je {(roje == -1).sum()} skladieb.\n")
    for cislo, velkost in velkosti.head(5).items():
        roj = kand[kand["roj"] == cislo]
        typicke = ", ".join(zanre(roj["track_id"]).head(3).index)
        priemer = ", ".join(f"{KRATKO[c]} {pekne(c, roj[c].median())}" for c in (volby or P[:3]))
        vypis(f"  Roj {cislo:>2}: {velkost:>5} skladieb, typické žánre: {typicke}")
        vypis(f"          {priemer}")
    if len(velkosti) > 5:
        vypis(f"  ... a ďalších {len(velkosti) - 5} menších rojov")

    # 3) Žánre: z najväčšieho roja; ak ich je menej ako 5, doberieme z ďalších rojov.
    poradie = list(velkosti.index)
    odporucane_zanre = []
    for cislo in poradie:
        for zaner in zanre(kand.loc[kand["roj"] == cislo, "track_id"]).index:
            if zaner not in odporucane_zanre and len(odporucane_zanre) < 5:
                odporucane_zanre.append(zaner)

    vypis(f"\n5 ŽÁNROV PRE TEBA (z roja {poradie[0]} s {velkosti.iloc[0]} skladbami):")
    for i, zaner in enumerate(odporucane_zanre, 1):
        vypis(f"  {i}. {zaner}")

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
            if len(odporucane) == 10:
                break
        if len(odporucane) == 10:
            break

    vypis("\n10 SKLADIEB PRE TEBA:")
    for i, s in enumerate(odporucane, 1):
        vypis(f"  {i:>2}. {s['track_name'][:40]} – {s['artists'][:30]}  [{s['track_genre']}]")
        if volby:
            detaily = ", ".join(f"{KRATKO[c]} {pekne(c, s[c])}" for c in volby)
            vypis(f"      {detaily}   (sedí {s['sedi']} z {len(volby)})")
    return "\n".join(riadky)


# %%
# =====================================================================
#  C. OKNO – rozbaľovacie menu pre každý parameter
# =====================================================================
def spusti_okno():
    okno = tk.Tk()
    okno.title("Spotify odporúčač (DBSCAN)")

    hore = ttk.Frame(okno, padding=12)
    hore.pack(fill="x")
    ttk.Label(hore, text="Aké skladby máš rád?", font=("", 12, "bold")).grid(
        row=0, column=0, columnspan=3, sticky="w", pady=(0, 8))

    menu = {}       # stĺpec -> rozbaľovacie menu
    for i, (stlpec, popis) in enumerate(PARAMETRE.items(), start=1):
        ttk.Label(hore, text=popis).grid(row=i, column=0, sticky="w", padx=(0, 12), pady=3)
        vyber = ttk.Combobox(hore, values=TVARY[stlpec], state="readonly", width=10)
        vyber.current(0)                                  # 0 = „nezáleží“
        vyber.grid(row=i, column=1, pady=3)
        info = ttk.Label(hore, foreground="gray")      # vedľa menu ukáže, čo úroveň znamená
        info.grid(row=i, column=2, sticky="w", padx=(12, 0))
        vyber.bind("<<ComboboxSelected>>",
                   lambda e, s=stlpec, v=vyber, l=info: l.config(text=rozsah(s, UROVNE[v.current()])))
        menu[stlpec] = vyber

    # Výstup: textové pole s posuvníkom
    dole = ttk.Frame(okno, padding=(12, 0, 12, 12))
    dole.pack(fill="both", expand=True)
    vystup = tk.Text(dole, width=110, height=28, font="TkFixedFont", wrap="word")
    posuvnik = ttk.Scrollbar(dole, command=vystup.yview)
    vystup.config(yscrollcommand=posuvnik.set)
    posuvnik.pack(side="right", fill="y")
    vystup.pack(side="left", fill="both", expand=True)

    def ukaz(text):
        vystup.delete("1.0", "end")
        vystup.insert("end", text)

    def odporuc_klik():
        # current() = poradové číslo vybranej možnosti v menu; 0 je „nezáleží“
        volby = {s: UROVNE[v.current()] for s, v in menu.items() if v.current() > 0}
        ukaz("Hľadám roje podobných skladieb ...")
        okno.config(cursor="watch")
        okno.update()                     # nech sa text ukáže hneď, výpočet trvá pár sekúnd
        try:
            ukaz(odporuc(volby))
        finally:
            okno.config(cursor="")

    def vynuluj():
        for v in menu.values():
            v.current(0)
            v.event_generate("<<ComboboxSelected>>")
        ukaz("")

    tlacidla = ttk.Frame(hore)
    tlacidla.grid(row=len(PARAMETRE) + 1, column=0, columnspan=3, sticky="w", pady=(10, 0))
    ttk.Button(tlacidla, text="Odporuč mi hudbu", command=odporuc_klik).pack(side="left")
    ttk.Button(tlacidla, text="Vynulovať", command=vynuluj).pack(side="left", padx=(8, 0))

    ukaz("Vyber úrovne parametrov (alebo nechaj „nezáleží“) a stlač „Odporuč mi hudbu“.")
    okno.mainloop()


if __name__ == "__main__":
    spusti_okno()