# PM-07 data sources

Nothing is downloaded to this PC. The Kaggle notebook reads the files where Kaggle mounts them.

| Item | Source | Licence / terms | Checksums |
|---|---|---|---|
| N-CMAPSS (arias2021ncmapss), "Turbofan Engine Degradation Simulation Data Set-2" | Original: NASA Prognostics Center of Excellence data set repository. **Copy used:** Kaggle dataset `bishals098/nasa-cmapss-2-engine-degradation` (10 HDF5 files with the NASA file names; the same copy PM-04 uses) | NASA open data; Kaggle licence field "U.S. Government Works". Cite arias2021ncmapss. Raw files are not redistributed in the code repository (download instructions only) | SHA-256 and byte size of every file used were computed in the notebook's prepare step (`results/data_manifest.json`); copied below |

## Files used (9) and excluded (1), fixed in PREREGISTRATION §2
| ID | File | Used |
|---|---|---|
| DS01 | N-CMAPSS_DS01-005.h5 | yes |
| DS02 | N-CMAPSS_DS02-006.h5 | yes |
| DS03 | N-CMAPSS_DS03-012.h5 | yes |
| DS04 | N-CMAPSS_DS04.h5 | yes |
| DS05 | N-CMAPSS_DS05.h5 | yes |
| DS06 | N-CMAPSS_DS06.h5 | yes |
| DS07 | N-CMAPSS_DS07.h5 | yes |
| DS08a | N-CMAPSS_DS08a-009.h5 | yes |
| DS08c | N-CMAPSS_DS08c-008.h5 | yes |
| DS08d | N-CMAPSS_DS08d-010.h5 | **no** (reported unreadable by cheng2026cruisebench; the notebook only logs whether it opens) |

Keys read: `A_dev/A_test` (unit, cycle, Fc, hs), `W_*` (4 scenario descriptors), `X_s_*` (14 measured sensors), `Y_*` (RUL). `X_v_*` (virtual sensors) and `T_*` (health parameters) are not read.

## Checksums (from `kaggle_output/results/data_manifest.json`, Kaggle run of 11 Dec 2026)
| File | bytes | SHA-256 |
|---|---|---|
| N-CMAPSS_DS01-005.h5 | 2,873,351,432 | `3abdcee2a3c8136e8880e5d43ac8cdf12ab9f7f3ab37145f23b24c11335afbed` |
| N-CMAPSS_DS02-006.h5 | 2,450,472,504 | `47971a68b239ecb756833218a95d68ded6eb7e63ee84e86671c8b188de1ca765` |
| N-CMAPSS_DS03-012.h5 | 3,693,395,776 | `f67cc4bd0cf927f09eb8e0198bd62c777e1c6213177cfc46d81cc43bba52c333` |
| N-CMAPSS_DS04.h5 | 3,752,493,952 | `2b58cbb78497679fadafe0761203b2ae3b0e4e1193039dc34ca25f17ecaeb2e6` |
| N-CMAPSS_DS05.h5 | 2,599,166,216 | `ef99ead42ac184503035895797c16e9a7e42554a08074aa760d0bba39db42e23` |
| N-CMAPSS_DS06.h5 | 2,549,159,720 | `91ccf478b21dd6337cfa608f20b647ec04228d59cf4ee59be87fad5f08b17b20` |
| N-CMAPSS_DS07.h5 | 2,714,714,776 | `2f88abc61a532d2e30a6e5ff100a511be4921484a6c7071bc8504e300da4d3bd` |
| N-CMAPSS_DS08a-009.h5 | 3,236,762,200 | `10ddf52e5441a05e3d0d8d797a34e0e5a9ac73dce8ae35d7b22d1ef224d24836` |
| N-CMAPSS_DS08c-008.h5 | 2,413,078,176 | `150bf696dcf4bbac84518f439ac0d491410037881e214c5b10c048a71770bb38` |

DS08d-010 (excluded): the Kaggle copy does not open with h5py (OSError('Unable to synchronously open file (truncated file: eof = 2885034848, sblock->base_addr = 0, stored_eo…), i.e. the file is truncated, which matches cheng2026cruisebench.
