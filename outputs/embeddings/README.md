# outputs/embeddings/ - model embeddings (reserved)

The current crop-type pipeline does not need embeddings. This folder is reserved for them (for example L-TAE or
Transformer encoder outputs for a later multimodal model); `reproduction/` is for embeddings of paper models such as
Presto. Rules when it is used (SKILLS.md, Skill 10): arrays (`*.npy`, `*.npz`, `*.pt`, `*.h5`, `*.parquet`) stay
local; commit a manifest JSON per array with path, shape, dtype, `np.isfinite(...).all()`, row count, pixel indices /
split and the source run.
