# Documentation

- [Linux usage](linux.md) covers GTK, the terminal build and desktop troubleshooting.
- [Architecture](architecture.md) maps the source directories, build targets and conversation state.
- [LFM3 decode benchmarks](optimization/lfm3-q4-k-m-decode.md) records the CPU and GPU comparisons.
- [LFM3 memory allocation and CPU placement](optimization/lfm3-cpu-memory.md) records resident memory and decode measurements for demand-paged CPU buffers.
- [LFM3 time to first token](optimization/lfm3-ttft.md) records the effects of batching the prompt and reusing decoded reply tokens.
- [Étude CPU et Kinetic](optimization/etude-cpu-kinetic-2026-11-26.md) compare des réponses naturelles, la mémoire et des pistes d'architecture.
- [Référence CPU et pistes d’architecture](optimization/reference-cpu-2026-11-27.md) mesure le débit sur trois réponses naturelles et chiffre le coût de la vérification par blocs.
- [Décodage spéculatif de LFM3 sur CPU](optimization/lfm3-speculation-cpu.md) mesure le coût du brouillon, de la vérification et des rejets.
- [Noyaux CPU et lecture sélective de la projection de sortie](optimization/lfm3-cpu-vnni-et-projection-2026-11-27.md) mesure les variantes VNNI, la conversion F16 native et le filtrage borné des logits.
- [Lectures FFN, tailles de pages et contexte long](optimization/lfm3-cpu-ffn-et-trafic-memoire-2026-11-27.md) mesure des moyens de réduire le trafic de poids et du cache d’attention sur CPU.
- [Cache d’attention sur contextes courts et longs](optimization/lfm3-cache-attention-fr-en-2026-11-27.md) compare le débit, le premier token et la mémoire en français et en anglais.
- [Optimisations CPU inspirées d’OpenSet LLM](optimization/lfm3-openset-cpu-2026-11-27.md) mesure la prélecture des poids, les produits Q4_K par groupes de lignes et le partage du cache d’attention.
- [Débit de génération avec les réglages par défaut](optimization/lfm3-debit-par-defaut-2026-11-27.md) mesure l’échantillonnage et plusieurs noyaux sur un récit, une explication et du code.
- [Répartition des projections CPU](optimization/lfm3-projections-cpu-2026-11-27.md) mesure le partage du travail entre threads et le déroulage Q4_K/Q6_K sur des réponses naturelles.
- [Prélecture et décompactage des poids sur CPU](optimization/lfm3-prefetch-cpu-2026-11-27.md) mesure la prélecture des pages du GGUF et le décompactage SIMD des échelles Q4_K.
- [Parcours direct des projections CPU](optimization/lfm3-parcours-direct-cpu-2026-11-27.md) mesure l’intégration des produits Q4_K et Q6_K à la boucle de lecture des poids.
- [Accumulation entière VNNI](optimization/lfm3-vnni-accumulation-2026-11-27.md) mesure les projections 512 bits, l’attention par tuiles et la fusion des convolutions courtes sur CPU.
- [Débit au fil d’une réponse longue](optimization/lfm3-debit-reponses-longues-2026-11-27.md) mesure le débit par tranche et décrit le noyau d’attention F16 groupé.
