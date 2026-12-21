
import json

from objects.email_sample import EmailSample
from model.email_feature_extractor import EmailFeatureExtractor


# Legge esclusivamente il training set.
with open("data/processed/train.json", encoding="utf-8") as file:
    records = json.load(file)

# Converte i record in oggetti EmailSample.
emails = [
    EmailSample(
        email_id=row["email_id"],
        subject=row["subject"],
        body=row["body"],
        label="PHISHING"
    )
    for row in records
]

# Calcola i parametri di normalizzazione.
extractor = EmailFeatureExtractor()
extractor.fit(emails)

# Salva media e deviazione standard.
extractor.save("data/configs/email_feature_stats.json")

print(f"Training: {len(emails)} email")
print("Parametri salvati correttamente.")

# Mostra un esempio di feature normalizzate.
features = extractor.extract(emails[0])

for name, value in features.items():
    print(f"{name}: {value:.4f}")
