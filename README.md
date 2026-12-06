# data-analyst — agent analyste de données conversationnel

Agent construit avec le **Mistral Agents SDK** (`mistralai-agents`). Vous lui donnez un lien
vers un fichier CSV de votre Google Drive et vous lui posez vos questions en langage naturel ;
il répond avec les chiffres réels de vos données.

## Fonctionnement

- **Google Drive** : le connecteur Studio `google_drive_mcp` agit avec **votre** connexion
  (on-behalf-of). L'agent extrait l'identifiant du fichier depuis le lien, récupère son contenu
  via les outils du connecteur, puis le charge en mémoire.
- **Outils d'analyse à périmètre fixe** (aucune exécution de code arbitraire, aucun sandbox) :
  - `load_csv` : charge le contenu CSV en mémoire pour la session ;
  - `describe_columns` : types, valeurs manquantes, uniques, statistiques par colonne ;
  - `filter_rows` : filtres à opérateurs fixes (eq, ne, gt, ge, lt, le, contains, startswith,
    endswith, in, between, is_null, not_null) ;
  - `group_aggregate` : agrégats par groupe (count, sum, mean, median, min, max, nunique, std)
    avec filtres optionnels et tri.
- **Mémoire** : les sessions d'un agent déployé sont durables ; l'historique de la conversation
  et le jeu de données chargé persistent d'un message à l'autre, dans la même session.

## Développement local

```bash
uv sync
uv run pytest -q          # tests des outils
MISTRAL_API_KEY=... uv run agents chat   # conversation locale
```

## Déploiement géré (Mistral Cloud)

1. Poussez ce dépôt sur GitHub et connectez GitHub dans
   [Mistral Studio → Connectors](https://console.mistral.ai/build/connectors).
2. Vérifiez que Google Drive est connecté sur votre compte dans le même écran.
3. Avec une clé API disposant de l'accès Workflows :

```bash
export MISTRAL_API_KEY=...
uv run agents deploy
```

Le déploiement est **hardened** par défaut (l'agent agit au nom de l'utilisateur de session).
Une fois déployé, la CLI affiche l'URL **Vibe Code Web** du type
`https://chat.mistral.ai/managed-agents/data-analyst?...` : ouvrez-la, collez un lien CSV
Drive, puis posez vos questions ; les messages suivants de la même conversation gardent le
contexte. L'agent est aussi joignable par son nom :

```bash
uv run agents chat data-analyst
```

Programmatiquement : `agents.Agent.load_from(agent_name="data-analyst")` puis
`start_session()` / `session.run(...)`.

## Limites connues

- Taille maximale d'un CSV : 20 Mo de texte.
- Les jeux de données sont gardés dans la mémoire du worker : après un redémarrage du worker,
  rechargez le fichier (l'agent vous le proposera).
- L'agent lit vos données via votre connexion Google Drive ; ne partagez la session qu'avec
  des personnes autorisées à voir ces données.
