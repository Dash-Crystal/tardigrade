"""Compatibility shim: the harness lineage kept the VPK and KV3 readers under
`vcs/`; this repo keeps them beside the packtools. lightmap_extract,
light_environment_extract and sky_extract still import `vcs.vpk` /
`vcs.kv3v5`, so these re-export the in-repo modules (packtools/ must be on
sys.path, which every one of those scripts arranges)."""
