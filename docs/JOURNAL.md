# Journal de bord

## Étape 0 — Mise en place (25-26/11/2026)

**Objectif :** préparer l'environnement de travail (dépôt, venv, dépendances,
Tesseract, test du LLM) avant de commencer le cœur NLP.

**Tâches réalisées :**
- Dépôt git initialisé, venv `venv_expense_assistant` (Python 3.12).
- Tesseract installé (v5.4.0, build UB Mannheim) via winget, langue `eng`.
- Ollama vérifié : modèles `qwen3` (texte) et `qwen2.5vl:7b` (vision) présents.
- `.gitignore` corrigé (venv, .env, données volumineuses, cache).
- `.env` / `.env.example` créés : modèle LLM et chemin Tesseract en variables.
- Script `src/test_llm.py` : appel `qwen3` via Ollama → réponse OK.

**Essais :**

| Élément | Paramètre | Résultat | Remarque |
|---|---|---|---|
| OCR | Tesseract 5.4.0, `eng` | installé, `--version` OK | langue suffisante pour CORD |
| LLM | `qwen3` via Ollama | réponse cohérente | lecture `.env` validée |

**Décisions retenues et pourquoi :**
- **Tesseract seul** comme OCR : baseline classique reconnue, produit un bruit
  mesurable (CER/WER) utile pour la comparaison texte parfait vs texte OCR.
- **`qwen3`** comme LLM texte par défaut : local, gratuit, déjà installé.
- `qwen2.5vl` noté comme piste OCR « bonus » pour le rapport, hors architecture.
- Nom du modèle et chemins dans `.env` (jamais en dur) → reproductibilité + secrets protégés.

**Problèmes rencontrés / solutions :**
- Tesseract absent au départ → installé via `winget` (UB-Mannheim.TesseractOCR).
- Tesseract pas sur le PATH → on pointera `pytesseract` via `TESSERACT_CMD` du `.env`.
- `.gitignore` ignorait `venv/` au lieu du vrai nom → corrigé en `venv_expense_assistant/`.

**Validations cochées :**
- [x] dépôt + venv + Python
- [x] Tesseract installé et vérifié
- [x] LLM joignable et répond
- [x] secrets/config hors du code (`.env`)

**Tag :** `etape-0`
