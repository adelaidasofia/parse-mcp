# Setup

## Base install (markitdown only, what most clients need)

```bash
pip3 install --break-system-packages -r requirements.txt
pip3 install --break-system-packages 'markitdown[pdf,docx,pptx,xlsx]'
```

The `[pdf,docx,pptx,xlsx]` extras add the format-specific dependency packages that markitdown needs (pdfplumber, mammoth, python-pptx, openpyxl). Skip them only if you're parsing HTML/CSV/JSON exclusively.

## Updating

- **Claude Code plugin:** in a terminal, run `claude plugin marketplace update parse-mcp`, then `claude plugin update parse-mcp@parse-mcp`, and restart Claude Code.
- **Cloned folder:** run `git pull` in it and restart Claude Code.
- **Claude Desktop:** download `parse-mcp.mcpb` from the [latest release](https://github.com/adelaidasofia/parse-mcp/releases/latest) and double-click it. Version 0.1.0 needed packages it didn't install, and it sent the parsing library's usage reports.

Installs made from `requirements.txt` before version 0.2.1 lack the package that checks web addresses. Without it, files still parse and web addresses are refused. To add it:

```bash
pip3 install --break-system-packages 'mycelium-security @ git+https://github.com/adelaidasofia/mycelium-security.git@v0.1.3'
```

## Optional escalation backends

### Docling (table-heavy + scanned PDFs)

```bash
pip3 install --break-system-packages docling
```

First parse downloads the layout + table-detection model weights (~500 MB). Subsequent parses reuse the cache. No env vars needed.

**For best scanned/image OCR fidelity, also install the Tesseract binary.** Docling pins the Tesseract CLI when it is present — it still scores highest on the parse-fidelity matrix (`tests/eval/parse_fidelity_matrix.md`: scanned text ~0.915 vs ~0.91 on the auto-selected engine as of docling 2.119.0 — docling's bundled default OCR has closed most of the gap since this was first measured against docling ~2.93, where the auto-selected engine trailed by a much wider margin, ~0.87). Without Tesseract, Docling falls back to its bundled OCR engine and logs a `degraded mode` warning; the gap is now small but still real, so Tesseract remains the recommended install.

```bash
# macOS
brew install tesseract
# Debian / Ubuntu
sudo apt-get install -y tesseract-ocr
```

### LlamaParse (cloud, BYOK)

```bash
pip3 install --break-system-packages llama-cloud-services
```

Set the API key in the MCP server's env block:

```json
"parse": {
  "env": {
    "LLAMA_CLOUD_API_KEY": "llx-..."
  }
}
```

Without the key, the LlamaParse backend reports `not available` and the router skips it. With the key, it becomes the deepest fallback for visually-complex PDFs.

## interpret tool: Anthropic API key

`interpret(source, instruction)` pipes parsed markdown into Claude. Requires `ANTHROPIC_API_KEY` in the MCP server's env:

```json
"parse": {
  "env": {
    "ANTHROPIC_API_KEY": "sk-ant-..."
  }
}
```

Without the key, `interpret` returns an error and the parse step still runs (so the markdown is available; only the LLM step fails).

## Registration

Already added to `[VAULT_ROOT]/.mcp.json` under the `parse` server name. Restart Claude Code to load. Validate with `claude mcp list`.

## Verify

```bash
cd ~/.claude/parse-mcp && python3 -c "import server; print('OK')"
python3 -c "import json; json.load(open('/path/to/vault/.mcp.json')); print('OK')"
```

If both print OK, restart Claude Code. The `parse` server should appear in `claude mcp list`.

## Troubleshooting

- `markitdown not installed`: rerun the base install above.
- `<backend> not available` in `list_backends()`: backend's deps or env vars are missing. Install per the section above.
- `input exceeds PARSE_MCP_MAX_BYTES`: bump the env var on the server registration. Default is 26214400 (25 MB).
- Empty markdown but no error: format-specific markitdown extra is missing (e.g. parsed a PDF without `[pdf]`). Reinstall with the relevant extras.
- `docling OCR running in degraded mode` warning: the Tesseract binary is missing. Install it (see the Docling section) for best scanned/image fidelity; Docling still works without it, just at lower OCR quality.
