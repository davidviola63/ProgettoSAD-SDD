### Gestione delle email anomale

Due email del dataset Nazario sono state escluse dal training set:

- E000001: 3.038.399 token
- E000534: 481.122 token

Entrambe superano considerevolmente il limite di 8.192 token
adottato per ModernBERT, comportando un troncamento superiore
al 98% del contenuto.

L'esclusione avviene dopo lo split, mantenendo invariati il
dataset originale e il test set.


## Sviluppi futuri

### Supporto a dataset multipli

Attualmente il progetto utilizza esclusivamente il dataset
Nazario. La generalizzazione riguarda principalmente i diversi
detector appartenenti alla famiglia BERT-like.

Una futura estensione potrà prevedere il supporto a dataset
differenti, attraverso configurazioni dedicate per la mappatura
delle etichette e l'adattamento della procedura di caricamento.

A tale scopo sono state mantenute le funzioni
load_label_mapping() e to_email_sample(), attualmente non
utilizzate nella pipeline sperimentale.