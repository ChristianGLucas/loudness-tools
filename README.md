# loudness-tools

Broadcast/streaming audio loudness measurement per **ITU-R BS.1770-4 / EBU R128** — integrated (gated) loudness in LUFS, momentary and short-term loudness time series, EBU Tech 3342 Loudness Range (LRA), true-peak (dBTP) estimation, and loudness/peak normalization to a target level (e.g. -23 LUFS EBU R128, -14 LUFS common streaming targets). Built for the [Axiom](https://axiomide.com) marketplace.

## Use it from your agent or app

Every node in this package is a **live, auto-scaling API endpoint** on the
[Axiom](https://axiomide.com) marketplace — call it from an AI agent or your
own code, with nothing to self-host.

**📦 See it on the marketplace:**
https://dev.axiomide.com/marketplace/christiangeorgelucas/loudness-tools@0.1.0

**Hook it up to an AI agent (MCP).** Add Axiom's hosted MCP server to any MCP
client and every node becomes a typed tool your agent can call — search the
catalog, inspect a schema, and invoke it directly.

```bash
# Claude Code
claude mcp add --transport http axiom https://api.axiomide.com/mcp \
  --header "Authorization: Bearer $AXIOM_API_KEY"
```

Claude Desktop, Cursor, or any config-based client:

```json
{
  "mcpServers": {
    "axiom": {
      "type": "http",
      "url": "https://api.axiomide.com/mcp",
      "headers": { "Authorization": "Bearer YOUR_AXIOM_API_KEY" }
    }
  }
}
```

**Call it from the CLI.** Audio input is a byte blob, so pass it via
`--input-file` rather than inline JSON:

```bash
# input.json: {"audio": {"data": "<base64-encoded WAV bytes>", "format": "wav"}}
axiom invoke christiangeorgelucas/loudness-tools/MeasureIntegratedLoudness --input-file input.json
```

**Call it over HTTP.**

```bash
curl -X POST https://api.axiomide.com/invocations/v1/nodes/christiangeorgelucas/loudness-tools/0.1.0/MeasureIntegratedLoudness \
  -H "Authorization: Bearer $AXIOM_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"audio": {"data": "<base64-encoded WAV bytes>", "format": "wav"}}'
```

### Get started free

Install the CLI:

```bash
# macOS / Linux — Homebrew
brew install axiomide/tap/axiom

# macOS / Linux — install script
curl -fsSL https://raw.githubusercontent.com/AxiomIDE/axiom-releases/main/install.sh | sh
```

**Windows:** download the `windows/amd64` `.zip` from the
[releases page](https://github.com/AxiomIDE/axiom-releases/releases), unzip
it, and put `axiom.exe` on your `PATH`.

Then `axiom version` to verify, `axiom login` (GitHub or Google) to
authenticate, and create an API key under **Console → API Keys**. Docs and
sign-up at **[axiomide.com](https://axiomide.com)**.

## The `Audio` envelope

Every node accepts (and normalization nodes optionally return) the same
`Audio` message:

| field           | type   | meaning                                                                              |
|-----------------|--------|---------------------------------------------------------------------------------------|
| `data`          | bytes  | WAV/RIFF file bytes, or raw interleaved PCM samples (see `format`)                    |
| `format`        | string | `"wav"` or `"pcm"`; empty auto-detects WAV from the RIFF magic bytes                  |
| `sample_rate`   | int32  | required for `format="pcm"`; ignored for WAV (read from the container)               |
| `channels`      | int32  | required for `format="pcm"`; ignored for WAV (read from the container)               |
| `sample_format` | string | for `format="pcm"`: `"int16"` (default), `"int32"`, or `"float32"`                    |

Audio is decoded with Python's stdlib `wave` module (WAV) or plain numpy
(raw PCM) — never `soundfile`/`libsndfile` or `librosa`/`audioread`, so the
whole dependency tree stays permissively licensed (see **License** below).
Multichannel audio follows ITU-R BS.1770-4's `[Left, Right, Center, Left
surround, Right surround]` channel weighting, up to 5 channels.

## Nodes

| Node | What it does |
|---|---|
| `MeasureIntegratedLoudness` | Whole-signal gated loudness in LUFS (BS.1770-4) |
| `MeasureMomentaryLoudness` | 400ms-window loudness time series (EBU R128 "M") |
| `MeasureShortTermLoudness` | 3s-window loudness time series (EBU R128 "S") |
| `MeasureLoudnessRange` | Loudness Range (LRA) in LU (EBU Tech 3342) |
| `MeasureTruePeak` | True-peak estimate in dBTP + plain sample peak in dBFS |
| `NormalizeToTarget` | Gain (dB) to reach a target integrated loudness (LUFS) |
| `NormalizeToPeak` | Gain (dB) to reach a target sample peak (dBFS) |
| `MeasureLoudnessReport` | Integrated loudness + LRA + true/sample peak in one call |

All measurement nodes accept an optional `filter_class` field: `""` /
`"K-weighting"` (default, the standard's primary frequency-weighting filter)
or `"DeMan"` (an alternate, independently-derived coefficient set that more
closely matches the literal ITU-R BS.1770-4 text — see pyloudnorm's docs).

Malformed, empty, non-finite, too-short, or too-many-channel input returns a
structured `error` field — never a raw exception.

## License

MIT. Wraps [pyloudnorm](https://github.com/csteinmetz1/pyloudnorm) 0.2.0
(MIT) — its own dependencies are numpy and scipy (both BSD-3-Clause). No
copyleft anywhere in the tree. pyloudnorm's own examples decode audio with
`soundfile` (LGPL-2.1, bundles compiled `libsndfile`); this package never
uses `soundfile` — audio is decoded with Python's stdlib `wave` module
instead, so the LGPL dependency never enters the tree.
