# SentimentThesisProject

Scraping di commenti Instagram e confronto tra modelli di sentiment analysis in italiano, valutati su un dataset etichettato manualmente. Progetto di tesi triennale.

## Risultati principali in sintesi

- **Dataset annotato:** **2.576 commenti** (1.038 positivi, 550 neutri, 988 negativi), di cui **376** composti solo da emoji.
- **Miglior configurazione:** **XLM-R Twitter su `text_clean`** (emoji native non tradotte) — **Macro-F1 = 0,698**, **QWK = 0,706**, **$K$ = 0,587**, **Accuracy = 73,56%**, inversioni di polarità `positivo ↔ negativo` = **6,91%**.
- **Traduzione delle emoji (`text_emoji`):** migliora significativamente solo **BERT italiano** (+0,082 Macro-F1), mentre peggiora **XLM-R Twitter**, **FEEL-IT** e **NLPTown stelle**.
- **Affidabilità a livello di post (29 post con $\ge 25$ commenti etichettati):** XLM-R Twitter (`text_clean`) stima il **Net Sentiment** con **MAE = 12,6 pp** e **Spearman $\rho = 0,939$**. Sul lato engagement emergono correlazioni positive significative tra `likes` e `polarizzazione` ($\rho = 0,790$) e tra `comments` e `neg_%` ($\rho = 0,703$).
- **Controllo inter-codificatore:** su **300 commenti** condivisi con una seconda persona (2 set da 150), l'accordo è del **75,3%** con **$K$ = 0,598** e **QWK = 0,688**.

> **Prima di etichettare i commenti** leggere `docs/linee_guida_etichettatura.md`: contiene le regole per assegnare `positivo`, `negativo` o `neutro` valutando ogni commento da solo, senza contesto.

---

## Setup rapido

Ogni script in `src/` può essere eseguito da solo dal terminale, senza aprire il notebook.

1. Apri il terminale nella cartella principale (`SentimentProject`).
2. Attiva l'ambiente virtuale: `source venv/bin/activate` (compare `(venv)` a inizio riga).
3. Se non l'hai ancora fatto, installa le dipendenze: `pip install -r requirements.txt`.
4. Compila `.env` nella cartella principale (usato da `scraping.py`) con `INSTAGRAM_USER=...` e `INSTAGRAM_PASSWORD=...` (vedi `.env.example`).

**Sintassi generale:**

```bash
python src/NOME_SCRIPT.py [argomenti] [--opzioni]
```

Per l'elenco delle opzioni di uno script: `python src/NOME_SCRIPT.py --help` (o `--h`).

---

## Script in `src/`

### 1. `scraping.py` — raccoglie post e commenti di un profilo

```bash
python src/scraping.py PROFILO [--posts N] [--comments M] [--reset-session]
```

| Parametro | Obbligatorio | Default | Significato |
|---|---|---|---|
| `PROFILO` | sì | | username del profilo pubblico, senza `@` |
| `--posts N` | no | 10 | quanti post tenere (i più commentati) |
| `--comments M` | no | 50 | massimo di commenti da leggere per ogni post |
| `--reset-session` | no | | cancella i cookie salvati e rifà il login con username e password |

**Esempio:**

```bash
python src/scraping.py uniurbit --posts 2 --comments 10
```

**Output** (in `data/raw/`, **sovrascritti** se si rilancia sullo stesso profilo — rinominarli prima per conservare la raccolta precedente):
- `posts_PROFILO.csv`: `likes`, `comments`, `url`, `caption` di ogni post.
- `commenti_PROFILO.csv`: `url_post`, `username`, `text`, `likes` di ogni commento.

**Note operative:**
- Chrome si apre da solo: durante la lettura dei post evitare di muovere il mouse sopra la finestra.
- Al primo avvio salva la sessione in `data/session/instagram_cookies.json` e la riusa nei lanci successivi. **Equivale alla password: non va mai caricato su GitHub.**
- Se il login fallisce, provare `--reset-session` (evitando troppi login ravvicinati per non farsi bloccare l'account da Instagram).
- Lanciabile anche dal notebook (Sezione 1, `RUN_SCRAPING = True`, tramite `scrape_profile`): le credenziali restano nel `.env` e non compaiono mai né nel codice né negli output.

---

### 2. `preprocessing.py` — prepara i dati e crea i set da etichettare

```bash
python src/preprocessing.py [--n N] [--seed S] [--set NN]
```

| Parametro | Obbligatorio | Default | Significato |
|---|---|---|---|
| `--n N` | no | 300 | quanti commenti estrarre per questo set |
| `--seed S` | no | 42 | seme del campionamento casuale (stesso seme e stessi dati = stesso campione) |
| `--set NN` | no | il primo libero | numero del set da creare (es. `03`) |

**Esempio:**

```bash
python src/preprocessing.py --n 150
```

**Cosa fa:** legge tutti i `data/raw/commenti_*.csv`, li prepara, stampa quanti commenti sono pronti (e quanti composti solo da emoji) e crea `data/labeled/etichettati_a_mano_NN.csv` (`NN` = `00`, `01`, `02`...) con colonne `comment_id`, `text_clean`, `label_true` (da compilare con `positivo`, `negativo` o `neutro` secondo `docs/linee_guida_etichettatura.md`).

**Regole sui set numerati:**
- I set sono **disgiunti**: uno stesso commento non viene estratto due volte.
- Un set esistente **non viene mai sovrascritto** (richiedere un numero già usato, es. `--set 00`, avvisa e si ferma).
- Se restano meno commenti di `--n` li estrae tutti avvisando; se non ne restano serve altro scraping.
- Gli altri script leggono di default **tutti** i set; con `--sets 00 01` si seleziona un sottoinsieme.
- Eventuali vecchi file senza numero (`etichettati_a_mano.csv` o `da_etichettare.csv`) vanno rinominati in `etichettati_a_mano_00.csv`.
- Rifacendo lo scraping i commenti possono cambiare, ma le etichette restano agganciate ai commenti ancora presenti grazie a `comment_id`.

---

### 3. `models.py` — classifica frasi o commenti con i modelli di sentiment

```bash
python src/models.py [MODELLI] [--text FRASE] [--dataset] [--sets NN ...] [--out FILE] [--neutral-threshold SOGLIA]
```

| Parametro | Obbligatorio | Default | Significato |
|---|---|---|---|
| `MODELLI` | no | tutti | nome intero o iniziale, separati da spazio: `f` = `feel_it`, `b` = `bert_italiano`, `x` = `xlmr_twitter`, `n` = `nlptown_stelle` |
| `--text FRASE` | no | 5 frasi fisse | frase da classificare (ripetibile più volte) |
| `--dataset` | no | | esegue i modelli sui commenti etichettati (su `text_clean` e `text_emoji`) e salva il CSV |
| `--sets NN [NN ...]` | no | tutti | quali set usare con `--dataset` (es. `--sets 00 01`) |
| `--out FILE` | no | `data/predictions/predizioni.csv` | percorso CSV di output (solo con `--dataset`) |
| `--neutral-threshold SOGLIA` | no | | per `feel_it` (privo di classe `neutro`): predizioni con confidenza sotto soglia (es. `0.7`) diventano `neutro` |

**Due modalità d'uso:**
- **Prova rapida (default):** classifica 5 frasi fisse o quelle passate con `--text`, stampa a video e **non crea file**.
- **Sul dataset (`--dataset`):** unisce `data/raw/` e i set di `data/labeled/`, classifica su `text_clean` e `text_emoji`, e salva un CSV (`comment_id`, `model`, `version`, `label_pred`). Il file viene aggiornato dopo ogni modello, così un errore a metà non fa perdere quanto già calcolato.

**Esempi:**

```bash
python src/models.py --dataset
python src/models.py --text "Bravo, complimenti!"
python src/models.py n --dataset --out data/predictions/nlptown.csv
```

**Note operative:**
- Le iniziali dei modelli vanno scritte **prima** delle opzioni (es. `python src/models.py f x --dataset --sets 00`).
- Al primo avvio ogni modello scarica i pesi da Hugging Face (centinaia di MB ciascuno, serve internet); ai lanci successivi usa la cache locale.
- `--dataset` richiede scraping, preprocessing ed etichette complete: se mancano o sono errate, si ferma indicando file e righe.
- Rilanciare `--dataset` sullo stesso `--out` **sovrascrive** il file ricalcolando tutti i set scelti.

---

### 4. `evaluate.py` — confronta predizioni dei modelli ed etichette manuali

```bash
python src/evaluate.py [--predictions FILE] [--sets NN ...] [--errors N] [--no-color] [--save] [--out-dir DIR]
```

| Parametro | Obbligatorio | Default | Significato |
|---|---|---|---|
| `--predictions FILE` | no | `data/predictions/predizioni.csv` | CSV prodotto da `models.py --dataset` |
| `--sets NN [NN ...]` | no | tutti | quali set usare (es. `--sets 00 01`) |
| `--errors N` | no | 0 | stampa **solo** N errori casuali per modello e versione, **senza statistiche** |
| `--no-color` | no | | disattiva i colori nel terminale |
| `--save` | no | | salva tabelle CSV e grafici PNG in `--out-dir` |
| `--out-dir DIR` | no | `data/results` | cartella di salvataggio con `--save` |

**Esempi:**

```bash
python src/evaluate.py
python src/evaluate.py --errors 5
```

**Prerequisiti:** scraping, preprocessing, etichette complete e `python src/models.py --dataset`.

**Output a video (senza `--errors`):**
1. **Riassunto del dataset:** totale commenti, distribuzione per classe, conteggio con emoji, set usati.
2. **Metriche per modello e versione (`text_clean` = emoji grezze, `text_emoji` = emoji tradotte):** accuracy, macro-precision, macro-recall, macro-F1, F1 per classe (affiancate nell'analisi da Kappa di Cohen $K$ e QWK), ripetute sui sottoinsiemi `tutti`, `con_emoji`, `solo_emoji` e `senza_neutro` (confronto equo con `feel_it`, che non predice `neutro`; i sottoinsiemi vuoti o identici a `tutti` vengono omessi).
3. **Emoji grezze vs tradotte:** test di McNemar per ciascun modello.
4. **Modelli a confronto:** test di McNemar a coppie (con correzione di Bonferroni) per ciascuna versione del testo.

**Con `--errors N`:** mostra solo N commenti sbagliati scelti a caso per modello e versione, con etichetta reale, predizione, testo esatto ricevuto dal modello e conteggio totale degli errori nel titolo.

**Colori (solo su terminale):** modelli in ciano, magenta, giallo e blu; `positivo` in verde, `negativo` in rosso. Disattivabili con `--no-color`, con la variabile d'ambiente `NO_COLOR`, oppure redirigendo l'output su file.

**File salvati con `--save`** (in `data/results/`, sovrascrivendo i precedenti):
- `metriche.csv`, `mcnemar_versioni.csv`, `mcnemar_modelli.csv`, `confusioni.csv`
- `predizioni_leggibili.csv` (una riga per commento con testo, etichetta reale e predizioni di tutti i modelli, apribile con Excel o Numbers)
- `macro_f1.png`, `matrici_confusione.png`

---

## Analisi aggiuntive nel notebook

Oltre alla pipeline degli script in `src/`, il notebook esegue due blocchi di valutazione dedicati:

- **Controllo inter-codificatore (seconda persona):** confronta le etichette principali con quelle dei file condivisi `etichette_seconda_persona_NN.csv` (2 set da 150 commenti, 300 in comune), calcolando accordo percentuale, **Kappa di Cohen ($K$)**, **QWK** e salvando le relative **matrici di confusione** in `data/results/`.
- **Analisi aggregata per post e profili (Sezione 7):** filtra i post con almeno **25 commenti etichettati** ($n = 29$), calcola le quote di sentiment reale e predetto (confrontando `xlmr_twitter` e `feel_it` su `text_clean`), misura l'errore sul **Net Sentiment** (`MAE`, bias medio, `scarto_net`, `abs_scarto_net`), valuta le **correlazioni per ranghi di Spearman ($\rho$)** con i metadati di engagement del post (`likes`, `comments`, `comm_per_100_like`) e salva lo scatter plot in `data/results/post_reale_vs_predetto.png`.

---

## Guida alle metriche

Il file delle predizioni contiene solo `comment_id` ed etichette; `evaluate.py` (e il notebook) le ricongiungono a testi, etichette manuali e metadati dei post per calcolare le misure seguenti.

### Matrice di confusione (esempio su 20 commenti)

Righe = etichetta reale, colonne = risposta del modello (`confusioni.csv`, `matrici_confusione.png`):

| | predetto positivo | predetto negativo | predetto neutro | totale |
|---|---:|---:|---:|---:|
| **vero positivo** | 8 | 1 | 1 | 10 |
| **vero negativo** | 1 | 4 | 1 | 6 |
| **vero neutro** | 2 | 0 | 2 | 4 |

Sulla **diagonale** ci sono le risposte giuste; fuori diagonale si vedono gli scambi tra classi, distinguibili in **errori lievi** (distanza 1, che coinvolgono `neutro`) e **inversioni di polarità** (distanza 2, `positivo ↔ negativo`).

### Accuracy, Precision, Recall, F1 e Macro-F1

- **Accuracy:** `giuste / totali`. Nell'esempio: `(8 + 4 + 2) / 20 = 0.70`. Da sola può ingannare con classi sbilanciate: se il 90% dei commenti è positivo, un modello che predice sempre `positivo` ottiene **0.90** di accuracy ma **0.47** di Macro-F1 (fa 0 sulle altre classi).
- **Precision (per classe):** tra i commenti chiamati *positivo*, quanti lo erano davvero? Es.: `8 / (8 + 1 + 2) = 8 / 11 = 0.73`.
- **Recall (per classe):** tra i commenti *davvero positivi*, quanti ne ha trovati? Es.: `8 / (8 + 1 + 1) = 8 / 10 = 0.80`.
- **F1 (per classe):** media armonica `2 · P · R / (P + R)`. Es.: `2 · 0.73 · 0.80 / (0.73 + 0.80) = 0.76`. Penalizza gli squilibri: con `P = 1.0` e `R = 0.1` la media aritmetica sarebbe `0.55`, mentre l'F1 è `0.18`. Nelle tabelle compaiono come `f1_positivo`, `f1_negativo`, `f1_neutro` (vuote se la classe non compare nel sottoinsieme).

| Classe | Precision | Recall | F1 |
|---|---:|---:|---:|
| positivo | 0.73 | 0.80 | 0.76 |
| negativo | 0.80 (4/5) | 0.67 (4/6) | 0.73 |
| neutro | 0.50 (2/4) | 0.50 (2/4) | 0.50 |

- **Medie Macro (`macro_precision`, `macro_recall`, `macro_f1`):** media semplice delle sole classi presenti nelle etichette reali, dando lo stesso peso a tutte. Nell'esempio: `macro_precision = 0.68`, `macro_recall = 0.66`, `macro_f1 = 0.66`. **Guardare prima `macro_f1` e `QWK`**, perché non si lasciano ingannare dallo sbilanciamento tra classi.

### Kappa di Cohen ($K$) e Quadratic Weighted Kappa (QWK)

- **Kappa di Cohen ($K$):** misura l'accordo oltre il caso. Scala orientativa: `0,41–0,60` moderato, `0,61–0,80` sostanziale, `> 0,80` quasi perfetto. Si usa sia per l'**accordo inter-codificatore** (te vs seconda persona) sia per valutare i modelli rispetto alle etichette manuali.
- **QWK:** estende il Kappa alla scala ordinale `negativo < neutro < positivo`, penalizzando **quattro volte di più** le inversioni di polarità (`positivo ↔ negativo`) rispetto agli errori lievi col `neutro`. È fondamentale anche per smascherare i collassi sulla classe maggioritaria (es. in `solo_emoji`).

### Colonne `n` e `subset`

- **`n`:** numero di commenti valutati (sotto 30 le percentuali oscillano molto e lo script avvisa).
- **`subset`:**
  - `tutti`: tutti i commenti etichettati.
  - `con_emoji`: commenti con almeno un'emoji (gli unici in cui `text_clean` e `text_emoji` differiscono).
  - `solo_emoji`: commenti composti esclusivamente da emoji.
  - `senza_neutro`: solo commenti etichettati `positivo` o `negativo` (confronto equo con `feel_it`).

### Test di McNemar e correzione di Bonferroni

- **McNemar (`solo_a_giusto` / `solo_b_giusto` o `solo_text_clean` / `solo_text_emoji`):** confronta due serie di predizioni sugli **stessi** commenti ignorando i casi in cui entrambe sono giuste o entrambe sbagliate. Se A e B fossero equivalenti, i due conteggi di disaccordo sarebbero simili.
- **`p_value`:** probabilità di osservare uno sbilanciamento almeno pari a quello misurato assumendo equivalenza. Convenzione: **`p < 0.05`** = differenza statisticamente supportata; un `p` alto **non** dimostra che i modelli siano uguali, ma solo che i dati non bastano a distinguerli. *Esempio:* 10 giusti solo per A contro 2 solo per B → `p = 0.039`.
- **`p_bonferroni`:** con 4 modelli ci sono 6 confronti a coppie; moltiplicando `p_value` per il numero di confronti (tetto a 1) si limitano i falsi positivi. *Esempio:* `0.039 · 6 = 0.23` (non più significativo). Usare `p_bonferroni` per i confronti tra modelli e `p_value` grezzo per il singolo test `clean` vs `emoji` di un modello.

### Metriche a livello di post e correlazione di Spearman

- **Net Sentiment:** `% pos - % neg` calcolato sui commenti del post (scala da `-100` a `+100`).
- **`scarto_net` / `abs_scarto_net` / MAE:** `scarto_net = net_pred - net_reale` (negativo se il modello sottostima, positivo se sovrastima); `abs_scarto_net = |net_reale - net_pred|` misura la distanza assoluta dall'errore zero; la media sui 29 post è il **MAE** in punti percentuali (`pp`).
- **`polarizzazione`:** `min(pos_%, neg_%)` — alta quando convivono molti commenti sia positivi sia negativi.
- **`copertura_%` e `comm_per_100_like`:** quota di commenti etichettati rispetto ai commenti totali dichiarati sul post, e densità di commenti ogni 100 like.
- **Spearman $\rho$:** misura la correlazione per ranghi tra due variabili sui 29 post. È **simmetrica** ($\rho(X, Y) = \rho(Y, X)$), **non indica causalità** e riduce l'effetto di scala dei post con volumi di like/commenti molto elevati.

### Altre colonne nei CSV salvati

- **`acc_text_clean`, `acc_text_emoji`** (`mcnemar_versioni.csv`): accuracy dello stesso modello sulle due versioni del testo.
- **`giuste`, `totali`** (`predizioni_leggibili.csv`): quante predizioni corrette su quante (modelli × versioni) per ogni commento. Ordinare per `giuste` crescente fa emergere i commenti più ambigui o le etichette da ricontrollare.
- **`set`:** numero del set di etichette di provenienza del commento.

---

## Problemi comuni

| Messaggio | Cosa fare |
|---|---|
| `ModuleNotFoundError` | l'ambiente virtuale non è attivo: `source venv/bin/activate` |
| `Credenziali mancanti: controlla il file .env` | controllare che `.env` esista nella cartella principale e contenga entrambi i valori |
| `Nessun file 'commenti_*.csv'` | lanciare prima `scraping.py`: serve almeno un file in `data/raw/` |
| `Interrotto: login non riuscito` | provare `--reset-session`; controllare credenziali o richieste di verifica sul telefono |
| `Modello 'z' sconosciuto` | usare il nome intero o l'iniziale valida: `f`, `b`, `x`, `n` |
| `Predizioni non trovate` | creare prima le predizioni: `python src/models.py --dataset` |
| `Impossibile partire: Etichette da correggere` | completare o correggere le righe indicate nel file segnalato (valori validi: `positivo`, `negativo`, `neutro`) |
| `Nessun set di etichette` | creare un set con `python src/preprocessing.py`; se si ha un vecchio file senza numero, rinominarlo `etichettati_a_mano_00.csv` |
| `Il set NN non esiste` | il messaggio elenca i set disponibili (es. `00, 01`) |
| `Tutti i commenti sono già in un set di etichette` | non restano commenti da estrarre: serve altro scraping |
| `commenti compaiono più volte nei set di etichette` | uno stesso commento è in due set (o duplicato nello stesso): rimuovere il doppione dal file |