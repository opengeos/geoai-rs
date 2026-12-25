# MCP Server

`geoai-mcp` implements a [Model Context Protocol](https://modelcontextprotocol.io/) (MCP) stdio server so AI assistants (Claude Code, Claude Desktop, Cursor, VS Code, and custom agents) can inspect rasters and run Segment Anything, DINOv2 change detection, SegFormer semantic segmentation, and CLIP/SigLIP zero-shot classification directly on local GeoTIFFs and remote Cloud Optimized GeoTIFFs (COGs).

## Starting the Server

Launch the server via the `geoai` CLI:

```bash
geoai mcp
```

Optional flags:

- `--device auto|cpu|cuda|metal`: default compute device for model inference (default: `auto`).
- `--cache-size <N>`: maximum number of encoded tile embeddings kept in the in-memory LRU cache (default: `8`).
- `--output-dir <DIR>`: optional directory confining where `segment_prompts`, `auto_mask_raster`, `change_detect_rasters`, `semantic_segment_raster`, and `search_raster` may write output files.
- `--input-dir <DIR>`: optional allowed input root directory (repeatable) confining which local rasters, prompt vectors, weights, configs, and tokenizers tools may read.
- `--no-remote`: reject remote raster URIs (`http://`, `https://`, `s3://`, `gs://`, `az://`).
- `--offline`: forbid Hugging Face Hub downloads and require explicit local model files.

A standalone `geoai-mcp` binary is also provided by the `geoai-mcp` crate.

## Trust Model

`geoai mcp` runs locally over stdio under the invoking user's permissions, matching local CLI tools like `terrio mcp`. When running with untrusted prompts or remote inputs, pass `--output-dir <DIR>`, `--input-dir <DIR>`, `--no-remote`, and/or `--offline` to confine file reads, writes, and network access.

## Client Configuration

Add `geoai` to your MCP client configuration (for example `.mcp.json` or Claude Desktop):

```json
{
  "mcpServers": {
    "geoai": {
      "command": "geoai",
      "args": ["mcp", "--cache-size", "8"]
    }
  }
}
```

## Tools

| Tool | Purpose |
| --- | --- |
| `list_models` | Lists available model presets across SAM, DINOv2, SegFormer, CLIP, and SigLIP, local Hugging Face cache status, active device, and tile cache counts. |
| `inspect_raster` | Reads metadata (dimensions, bands, data type, CRS, bounds, overviews, and planned tile count) from a local GeoTIFF or remote COG URL without downloading the entire file. |
| `segment_prompts` | Runs point, background point, bounding box, or vector-file prompts on a raster, returning GeoJSON and/or writing GeoPackage, GeoJSON, FlatGeobuf, GeoParquet, or mask GeoTIFF output. |
| `auto_mask_raster` | Runs tiled automatic mask generation over a whole scene or AOI bounding box, deduplicating masks across tile overlaps and writing vector or raster output. |
| `change_detect_rasters` | Runs dense DINOv2 patch-embedding change detection between two co-registered rasters (or an AOI), writing a continuous cosine-distance GeoTIFF and optional change polygons. With `polygons_path`, `layer` (default `changes`), `simplify`, `sieve`, `min_area`, `eight_connected`, and `dst_crs` control the vector output. |
| `semantic_segment_raster` | Runs tiled SegFormer semantic segmentation over a raster (or an AOI), writing a `UInt16` class GeoTIFF or polygonized class vectors and returning summary counts and class histograms. |
| `classify_raster` | Runs zero-shot CLIP or SigLIP classification on a raster (or an AOI) against candidate text labels and returns ranked probabilities. |
| `search_raster` | Runs tiled zero-shot CLIP or SigLIP visual search across a raster (or an AOI) for a natural-language query, returning top-K matching tile bounds/scores and optional footprint vectors. |

## Embedding Cache Behavior

`segment_prompts` caches both loaded model weights and encoded tile embeddings in memory. When an agent refines a mask by adding foreground points, background exclusion points, or additional boxes within an already-encoded tile, the server reuses the cached tile embedding and skips re-running the image encoder. Each `segment_prompts` response includes `cache_hits`, `cache_misses`, and `cached_tiles` fields.

For 8-bit (`u8`) rasters and fixed stretches, containment reuse preserves the previously encoded tile framing for interactive speed, so a refinement can differ slightly from a fresh call re-centered on the updated prompts (`cache_hits > 0` indicates when an existing tile embedding was reused). For window-dependent stretches (`minmax`, `percentile`), cached tiles are only reused on an exact window match.
