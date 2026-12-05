"""Agents of the Maamora deforestation early-detection system.

Agents never call each other: each one reads its inputs from shared storage
(``data/`` files + index/database) and writes its outputs there.

- ``collector``  : Collecteur-Imagerie (Sentinel-2 download, masking, tiling)
- ``detector``   : Détecteur-Changement (stub, Phase 4)
- ``classifier`` : Classificateur-Cause (stub)
- ``alerter``    : Alerteur-Géolocalisé (stub)
"""
