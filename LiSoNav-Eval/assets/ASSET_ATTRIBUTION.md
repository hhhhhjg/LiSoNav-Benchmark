# Movable-object asset attribution

LiSoNav-Eval uses YCB- and HSSD-derived objects. `source_dataset_map.json`
records the source family for each object.

## YCB-derived objects

- Source: Yale-CMU-Berkeley Object and Model Set
- Project: <https://www.ycbbenchmarks.com/>
- License: Creative Commons Attribution 4.0 International (CC BY 4.0)
- License text: <https://creativecommons.org/licenses/by/4.0/legalcode>
- Modifications: Habitat-Sim-compatible meshes, collision meshes, object
  configurations, descriptions, and reference renders.

## HSSD-derived objects

- Source: Habitat Synthetic Scenes Dataset (HSSD)
- Project: <https://3dlg-hcvc.github.io/hssd/>
- Distribution page: <https://huggingface.co/datasets/hssd/hssd-hab>
- License: Creative Commons Attribution-NonCommercial 4.0 International
  (CC BY-NC 4.0)
- License text: <https://creativecommons.org/licenses/by-nc/4.0/legalcode>
- Modifications: Habitat-Sim-compatible meshes, collision meshes, object
  configurations, descriptions, and reference renders.

The Changing Supporting Surfaces extension includes eight HSSD models in
`movable_supports/` under the same CC BY-NC 4.0 license. Render meshes are
unchanged. Configurations and collision assets are packaged for Habitat-Sim.
The following entries identify the original HSSD objects.

- bench (Adi Shearling Vanity Bench) `xxxxfa501229xf083x4e96x9403xb9d72bfee777`
- chair (Laurent Upholstered Counterstool) `6c9aa52e4a417c266107a4738ebaf7a223820b50`
- nightstand (Modus Printer Trolley, Oak) `3750c1d708079a103ee2c64a9215d8ba8b10e86f`
- office_chair (JULES junior desk chair) `9b97ef746dc88a084b304f23ce1f95fc2bbb6539`
- pouffe (Theia Stool) `6b8560c24eae9f95482246d6b85d02df689b00ce`
- sofa_chair (Kids Armchair) `ed1e356729de6b69807efb6fe0cdfea736dedc64`
- stool (Magnolia Home Remy Accent Table By Joanna Gaines) `bd56d4725e1b90d5a765627589542817e9e99280`
- table (21 Inch Round Grey And Brown Wood Carved Top Accent Table) `1c3ca195a923c9a2a65f1f73b6d6e3256c768399`

Because these assets contain HSSD-derived material, their use and
redistribution are limited to non-commercial purposes
unless separate permission is obtained. No endorsement by the original
dataset creators is implied.
