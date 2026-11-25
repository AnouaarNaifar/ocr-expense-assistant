"""Test de connexion au LLM via Ollama (etape 0).

Objectif : verifier que le coeur generatif du projet fonctionne,
c'est-a-dire qu'on peut envoyer une question au modele defini dans .env
et recevoir une reponse.

Lance : venv_expense_assistant/Scripts/python.exe src/test_llm.py
"""

import os
import sys

from dotenv import load_dotenv
from ollama import Client


def main() -> int:
    # 1) Lire la configuration depuis .env (pas de valeurs en dur)
    load_dotenv()
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    model = os.getenv("OLLAMA_MODEL")

    if not model:
        print("ERREUR : OLLAMA_MODEL absent de .env")
        return 1

    print(f"Hote Ollama : {host}")
    print(f"Modele      : {model}")
    print("-" * 40)

    # 2) Envoyer une question simple au modele
    question = "Reponds en une phrase : a quoi sert un ticket de caisse ?"
    client = Client(host=host)

    try:
        reponse = client.chat(
            model=model,
            messages=[{"role": "user", "content": question}],
        )
    except Exception as exc:  # connexion / modele manquant / etc.
        print(f"ERREUR lors de l'appel au LLM : {exc}")
        return 1

    # 3) Afficher la reponse
    print(f"Question : {question}")
    print(f"Reponse  : {reponse['message']['content'].strip()}")
    print("-" * 40)
    print("OK : le LLM repond. Test valide.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
