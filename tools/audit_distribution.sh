#!/usr/bin/env bash
# Local-only review. Keep logs, SBOMs, path samples and host metadata private until reviewed.
set -euo pipefail
umask 077
if [[ $# != 3 ]]; then
    echo 'usage: bash tools/audit_distribution.sh RELEASE_DIRECTORY IMAGE.tar NEW_REPORT_DIRECTORY' >&2
    exit 2
fi
release=$1
archive=$2
out=$3
tools=$(cd "$(dirname "$0")" && pwd)
python=${PYTHON:-python3}
syft=${SYFT:-syft}
export SYFT_CHECK_FOR_APP_UPDATE=false

test -s "$archive"
archive_identity() { stat -Lc '%d:%i:%s:%y:%z' -- "$archive"; }
original=$(archive_identity)
test -s "$release/image.json"
test -s "$release/build-records.json"
mkdir "$out"
# Syft can reject individual tar entries over 2 GiB with the oci-archive source.
# Keep the blobs compressed and use the native OCI layout reader.
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
"$syft" version > "$out/syft-version.txt"
(cd "$release" && sha256sum --strict -c SHA256SUMS) > "$out/release-check.log"
"$python" -B "$tools/audit_layers.py" "$archive" --image-json "$release/image.json" \
    --scratch --require-provenance --oci-dir "$work/oci" > "$out/layers.json"
"$syft" scan "oci-dir:$work/oci" --platform linux/amd64 \
    -o "spdx-json=$out/sbom.spdx.json" -o "syft-json=$out/sbom.syft.json"
"$python" -B - "$release" "$out" <<'PY'
import json
from pathlib import Path
import sys

release, output = map(Path, sys.argv[1:])
def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

identity = read(release / "image.json")
build = read(release / "build-records.json")
receipt = read(release / "receipt.json")
layers = read(output / "layers.json")
sbom = read(output / "sbom.syft.json")
source = sbom["source"]["metadata"]
if not (identity["revision"] == build["revision"] == receipt["revision"] and
        identity["version"] == receipt["version"] and
        identity["image_id"] == build["stages"]["full"]["image_id"] == layers["image_id"] and
        source["imageID"] == layers["config"] and source["manifestDigest"] == layers["manifest"]):
    sys.exit("Source, builder, archive and SBOM identities must agree")
if not sbom["artifacts"] or not read(output / "sbom.spdx.json")["packages"]:
    sys.exit("Empty software inventory")
if any(layers["counts"].get(key) for key in ("git", "dotenv", "unsafe_path")):
    sys.exit("Unexpected Git history, environment files or unsafe paths in image layers")
print(f"Matched {identity['revision']} with {len(layers['layers'])} layers and {len(sbom['artifacts'])} catalog entries.")
PY
(cd "$(dirname "$archive")" && sha256sum -- "$(basename "$archive")") > "$out/image.sha256"
if [[ $(archive_identity) != "$original" ]]; then
    echo 'Image archive changed during review' >&2
    exit 1
fi
(cd "$out" && sha256sum *.json *.txt *.log image.sha256 > SHA256SUMS)
echo "Review path matches and applicable redistribution terms before sharing any artifacts."
