# Décodage spéculatif DSpark sur LFM3 en CPU

Le brouillon communautaire DSpark pour LFM3 propose plusieurs tokens.
llama.cpp vérifie ces tokens avec le modèle principal, selon le même
principe général que le décodage MTP de Bonsaï. Le brouillon a quatre
couches d’attention et un vocabulaire de proposition de 32 000 tokens.
Les poids Q4_K_M du modèle principal restent identiques.
[Modèle DSpark](https://huggingface.co/rasyosef/LFM3-1.7B-DSpark-GGUF/tree/8eb1b8ae46f7186c76cdaf861feff39ab150163d) · [Support DSpark dans llama.cpp](https://github.com/ggml-org/llama.cpp/pull/25173)

## Protocole

Intel Core i7-1195G7, quatre threads CPU, contexte de 4 096 tokens,
cache K/V F16 et une conversation active à la fois. Mini Inference
utilise le binaire Release de l’étude OpenSet, basé sur `cfd80f8`.
Le serveur expérimental vient de llama.cpp `074f1f3f`, compilé avec
GCC 13.3 en Release natif. Les variantes du serveur partagent ce
binaire et les mêmes paramètres. Les brouillons Q4_0 et Q4_K_M sont
quantifiés localement à partir du brouillon F16, avec `llama-quantize`.
[Révision llama.cpp](https://github.com/ggml-org/llama.cpp/tree/074f1f3f730c1d17f34645d62c1859c74bedbdd8)

Une réponse de 64 tokens pour chacun des trois premiers tours de
[l’étude Kinetic](kinetic-cpu-comparison-2026-11-29.md#prompts), récit
martien en anglais, explication Linux en français et code Python
pour une file SQLite. Le benchmark utilise la sélection du token
le plus probable pour comparer les identifiants générés. Le serveur
est préchauffé par une courte réponse distincte et le cache de
préfixe est désactivé sur les requêtes mesurées. Le débit compte les
intervalles entre le premier et le dernier token. Le RSS du serveur
est le pic du processus pendant l’ensemble des requêtes.

Le gain apparié est la médiane des trois écarts par question face
au même serveur avec DSpark désactivé. Le débit de Mini Inference
mesure le chat actuel sur le même ensemble. Les mesures couvrent
du dialogue court et un seul réglage d’échantillonnage. L’annonce du
brouillon allant jusqu’à 3,1× vient d’un banc vLLM sur GPU avec un
autre format du modèle principal.
[Résultats et matériel du brouillon](https://huggingface.co/LiquidAI/LFM3-1.7B/discussions/29)

## Résultats

| Configuration | Récit, tok/s | Linux, tok/s | SQLite, tok/s | Médiane, tok/s | Écart apparié | RSS, Mio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mini Inference actuel | 25,32 | 25,60 | 25,62 | 25,60 | — | 1 122 |
| llama.cpp, sans brouillon | 23,33 | 24,42 | 23,65 | 23,65 | — | 1 891 |
| DSpark Q8_0, largeur 2 | 19,67 | 17,30 | 21,33 | 19,67 | −15,67 % | 2 328 |
| DSpark Q4_0, largeur 2 | 20,10 | 18,21 | 22,16 | 20,10 | −13,84 % | 2 303 |
| DSpark Q4_K_M, largeur 4 | 17,74 | 16,79 | 21,80 | 17,74 | −23,97 % | 2 306 |

- DSpark Q8_0, largeur 2 accepte 72 tokens sur 229, reproduit 3/3 suites de tokens et donne un écart apparié de −22,31 % face à Mini Inference.
- DSpark Q4_0, largeur 2 accepte 74 tokens sur 228, reproduit 3/3 suites de tokens et donne un écart apparié de −20,62 % face à Mini Inference.
- DSpark Q4_K_M, largeur 4 accepte 78 tokens sur 425, reproduit 2/3 suites de tokens et donne un écart apparié de −29,96 % face à Mini Inference.

Les variantes DSpark ont été écartées après cette série. Le modèle
principal lit environ 1,1 Go de poids. Le brouillon ajoute ses
propres lectures, puis la vérification doit traiter les propositions.
Sur ces réponses, le temps économisé par les tokens acceptés
reste inférieur à ce coût.

## Reproduction

Compiler `llama-server` à la révision ci-dessus avec `-DGGML_NATIVE=ON`
et `-DGGML_OPENMP=OFF`, puis le lancer sur un socket local.
Pour le contrôle, omettre les arguments à partir de `-md`.

```sh
llama-server -m "$model" -ngl 0 -t 4 -tb 4 --poll 0 -c 4096 -b 512 -ub 512 \
  -fa on -np 1 --host /tmp/lfm3-bench.sock --no-warmup --cache-ram 0 \
  --no-ui --fit off -md "$draft" -ngld 0 -td 4 --spec-type draft-dspark \
  --spec-draft-n-max 2 --spec-draft-n-min 0 --spec-draft-p-min 0
```

Envoyer à `/completion` la question formatée en ChatML avec le
message système de Mini Inference et le suffixe `<think></think>`.
Utiliser `temperature: 0`, `seed: 2026`, `n_predict: 64`,
`stream: true`, `return_tokens: true` et `cache_prompt: false`.
Le dernier événement contient le nombre de tokens proposés et
acceptés. Pour mesurer Mini, utiliser `mini-inference-bench --model
"$model" -g -t 4 -c 4096 -s 2026 -n 64 -p "$question"`.
