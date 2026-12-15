# Progress notes (Andrei / Ramulica) — draft for team report

## Ce am făcut

1. Am încărcat **CLEAR Corpus** (~4724 excerpts) din `scrosseye/CLEAR-Corpus`.
2. Am definit cele 2 probleme pe CLEAR:
   - **Text classification:** Lit vs Info (`Categ`)
   - **Next-character prediction:** fereastră de 32 caractere → următorul caracter
3. Am implementat și rulat:
   - **KNN** (`sklearn`)
   - **Backprop NN** (PyTorch MLP / CharMLP)
   - **Forward-Forward** (adaptare după `mpezeshki/pytorch_forward_forward`; repo-ul `Blindseer1/forward-forward` e gol)
4. Am testat și varianta FF discutată în sedință: **goodness per clasă + softmax CE, fără negative data** (`forward_forward_competitive`).

## Rezultate preliminare

### Text classification (Lit / Info), TF-IDF 2000 features

| Model | Accuracy | Note |
|---|---:|---|
| KNN (k=7) | **91.2%** | baseline rapid |
| Backprop NN | **91.0%** | MLP 256-128, ~12 epoci |
| FF overlay (Pezeshki) | 51.2% | aproape de șansă pe TF-IDF; necesita tuning |
| FF competitive (CE goodness) | **93.1%** | varianta din sedință, fără negative data |

### Next-character prediction (vocab ~113 chars)

| Model | Accuracy | Note |
|---|---:|---|
| KNN | 13.5% | features = char-ids scalate |
| Backprop NN | **35.2%** | embedding + MLP, 8 epoci |
| FF competitive | 17.5% | bag-of-chars pe fereastră; peste șansă (~0.9%), sub backprop |

## Decizii de design

- CLEAR e folosit pentru **ambele** task-uri (ca în împărțirea din sedință).
- Clasificarea de text = **gen** (Lit/Info), nu scorul BT (continuu); scorul BT rămâne opțional ca tercile (`--task readability`).
- FF pe text: pe lângă overlay clasic Hinton, am prioritarizat varianta **competitive / CE goodness** din discuție.

## Blocare / next steps

- FF overlay clasic pe TF-IDF e slab; vom continua pe varianta competitive + hyperparams.
- Next-char FF: input bag-of-chars pierde ordinea; următorul pas = features cu poziție / embedding local, mai multe epoci.
- De aliniat metrici comune cu Vlad/Luca (același seed, același split, același format de rezultat JSON).

## Cum se rulează

```bash
pip install -r requirements.txt
python src/train_text_clf.py --task category
python src/train_nextchar.py
```

Rezultate: `results/text_clf_category.json`, `results/next_char.json`.
