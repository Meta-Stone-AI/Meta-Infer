#!/usr/bin/env bash
# Extract only the verified upstream package in a private build directory.
set -euo pipefail
work=$1
rev=dfcafb2d952b6472d62626b13f94bc7c4b482841
archive=${METAINFER_STEP5_ARCHIVE:-}
if [[ -z $archive ]]; then
    archive=$work/preview.tar.gz
    curl -fsSL --retry 3 "https://codeload.github.com/sgl-project/sglang/tar.gz/$rev" -o "$archive"
fi
echo "671b0478395aa2dd81a663df398040eb44acfb341ef366cc2b8fc2ddcf6ecee0  $archive" | sha256sum -c -
mkdir "$work/step5-upstream"
tar xzf "$archive" -C "$work/step5-upstream" --strip-components=1 "sglang-$rev/python/sglang"
