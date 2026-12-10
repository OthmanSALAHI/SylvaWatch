"""Agents of the Maamora deforestation early-detection system.

Agents never call each other: each one reads its inputs from shared storage
(``data/`` files + index/database) and writes its outputs there.

- ``collector``  : Collecteur-Imagerie (Sentinel-2 download, masking, tiling)
- ``detector``   : Détecteur-Changement (seasonal composites, change scores, early single-image mode)
- ``classifier`` : Classificateur-Cause (explained rules on the polygon features of ``features``)
- ``alerter``    : Alerteur-Géolocalisé (deduplicated, prioritised alerts in ``db``, e-mail)
"""
