#!/usr/bin/env bash
# For contributors: sets up llama.cpp to compare the engine with, one part at a time.
#   tools/setup-llama.sh             go through the parts
#   tools/setup-llama.sh --dry-run   the same questions, nothing is changed
# Only the comparison with llama.cpp and the checks that read a dump need it. Running Elbowroom does not, nor does `tools/check.sh quick`.
# Nothing here uses sudo. Stop at any point and run it again: what is there already is found.
set -uo pipefail
cd "$(dirname "$0")/.."

# the llama.cpp the checks were tried with. Git holds what it fetches against the commit's hash
LLAMA_TAG=b13144
LLAMA_COMMIT=279ba5e94eafd82b0ef120dcfae8ba09af4ddc12
LLAMA_URL=${ELBOW_LLAMA_URL:-https://github.com/ggml-org/llama.cpp}   # another address only for a mirror
FOLDER=$PWD/llama.cpp

dry=0
case "${1:-}" in
  '') ;;
  --dry-run) dry=1 ;;
  *) sed -n '2,6p' "$0" | cut -c3-; exit 2 ;;
esac
. tools/ask.sh

LLAMA_DIR='' LLAMA_BIN='' MODEL=''
[ ! -f elbowroom.conf ] || . ./elbowroom.conf

# is_source DIR: a llama.cpp source folder that knows the model
is_source() { [ -f "$1/include/llama.h" ] && [ -f "$1/tools/mtmd/mtmd.h" ] && [ -f "$1/src/models/qwen4exp.cpp" ]; }
# why_not DIR: says what is missing for is_source
why_not() {
  if [ ! -d "$1" ]; then echo "  There is no folder $1."
  elif [ -f "$1/include/llama.h" ] && [ -f "$1/tools/mtmd/mtmd.h" ]; then echo "  That llama.cpp is too old: it does not know Qwen4. It takes $LLAMA_TAG or newer."
  else echo "  That is not a llama.cpp source folder. An installed llama.cpp has the programs only; this needs its source and libraries too."; fi
}
# find_bin DIR: prints the newest folder of a build that has all the libraries
find_bin() {
  local b newest=''
  for b in "$1"/*/bin; do
    [ -f "$b/libllama.so" ] && [ -f "$b/libmtmd.so" ] && [ -f "$b/libggml.so" ] && [ -f "$b/libggml-base.so" ] || continue
    if [ -z "$newest" ] || [ "$b/libllama.so" -nt "$newest/libllama.so" ]; then newest=$b; fi
  done
  [ -n "$newest" ] && echo "$newest"
}
# which_version DIR: says how it stands to the version that was tried, as far as git can tell
which_version() {
  if [ "$(git -C "$1" rev-parse HEAD 2> /dev/null)" = "$LLAMA_COMMIT" ]; then ok "it is $LLAMA_TAG, the version the checks were tried with"
  elif git -C "$1" merge-base --is-ancestor "$LLAMA_COMMIT" HEAD 2> /dev/null; then note "it is newer than $LLAMA_TAG, which the checks were tried with. The test at the end shows whether it will do."
  elif git -C "$1" merge-base --is-ancestor HEAD "$LLAMA_COMMIT" 2> /dev/null; then note "it is older than $LLAMA_TAG, and Qwen4 was still being mended then. Better update it."
  else note "its version cannot be told. The checks were tried with $LLAMA_TAG; the test at the end shows whether this one will do."; fi
}

(( dry )) && echo "Dry run: nothing will be changed."
echo "For contributors: this sets up llama.cpp to compare the engine with. Running Elbowroom does not need it."

bold "1 of 4: tools to build with"
missing=''
for t in git g++ cmake; do "$t" --version > /dev/null 2>&1 || missing+=" $t"; done
if [ -z "$missing" ]; then ok "git, g++ and cmake"
else
  note "missing, or does not start:$missing"
  echo "  Your distribution has them as packages (g++ is gcc-c++ on Fedora)."
  (( dry )) || stop "Install them first, then run $0 again."
fi

bold "2 of 4: llama.cpp"
dir='' bin=''
for d in "$LLAMA_DIR" "$FOLDER"; do if [ -n "$d" ] && is_source "$d"; then dir=$d; break; fi; done
if [ -n "$dir" ]; then
  ok "found: $dir"
  ask "[k]eep it, choose [a]nother or [q]uit? (k)" kaq; [ "$answer" != q ] || stop
  [ "$answer" = k ] || dir=''
fi
while [ -z "$dir" ]; do
  echo "  Needed: llama.cpp $LLAMA_TAG or newer, its source and its libraries."
  ask "[d]ownload $LLAMA_TAG, [p]oint to a folder you have or [q]uit? (d)" dpq
  case "$answer" in
    q) stop ;;
    p)
      printf '  folder: '; read -r where || stop "No answer to read."
      [ -n "$where" ] || continue
      where=${where/#\~/$HOME}
      if is_source "$where"; then dir=$(realpath "$where"); else why_not "$where"; fi ;;
    d)
      if is_source "$FOLDER" && [ "$(git -C "$FOLDER" rev-parse HEAD 2> /dev/null)" = "$LLAMA_COMMIT" ]; then dir=$FOLDER; break; fi
      # a fetch that was cut short leaves a repository without a commit: that one is ours to go on with
      if [ -e "$FOLDER" ] && { [ ! -d "$FOLDER/.git" ] || git -C "$FOLDER" rev-parse -q --verify HEAD > /dev/null; }; then
        echo "  There is something else in $FOLDER already. Move it away, or point to it."; continue
      fi
      echo "  From $LLAMA_URL into llama.cpp/ here: about 41 MB to fetch, 210 MB unpacked, 270 MB once built."
      echo "  Delete that folder to be rid of it."
      ask "[y]es, fetch it, or [n]o? (y)" yn; [ "$answer" = y ] || continue
      if (( dry )); then echo "  would fetch commit $LLAMA_COMMIT"; break; fi
      git init -q "$FOLDER" && git -C "$FOLDER" fetch --depth 1 "$LLAMA_URL" "$LLAMA_COMMIT" \
        && git -C "$FOLDER" -c advice.detachedHead=false checkout -q FETCH_HEAD || stop "llama.cpp could not be fetched."
      is_source "$FOLDER" || stop "What came is not the llama.cpp this expects."
      dir=$FOLDER ;;
  esac
done
if [ -z "$dir" ]; then echo "  would build it, make the tools and test them"; bold "Done"; echo "  Nothing was changed."; exit 0; fi
which_version "$dir"

# the build of the last time, if it is of this folder
case "$LLAMA_BIN" in "$dir"/*/bin) [ ! -f "$LLAMA_BIN/libmtmd.so" ] || bin=$LLAMA_BIN ;; esac
[ -n "$bin" ] || bin=$(find_bin "$dir")
if [ -n "$bin" ]; then ok "built already, in $bin"
else
  build=$dir/build; [ ! -e "$build" ] || build=$dir/build-elbowroom
  echo "  No build with all the libraries there. This builds one in $build, for the processor: a few minutes at most on a fast machine."
  ask "[b]uild it or [q]uit? (b)" bq; [ "$answer" = b ] || stop "The rest needs that build."
  run cmake -S "$dir" -B "$build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_USE_PREBUILT_UI=OFF || stop "llama.cpp could not be configured."
  run cmake --build "$build" -j "$(nproc)" --target llama mtmd llama-perplexity || stop "The build of llama.cpp failed."
  bin=$build/bin
fi
[ -x "$bin/llama-perplexity" ] || note "this build has no llama-perplexity, which writes the file for \`tools/check.sh gate\`. The rest works without."

bold "3 of 4: the tools that write dumps"
echo "  Builds dump-ref, dump-image and dump-vision in target/, against that llama.cpp."
sub=${bin#"$dir"/}
run tools/build-dump-ref.sh "$dir" "${sub%/bin}" && run tools/build-dump-image.sh "$dir" "$bin" && run tools/build-dump-vision.sh "$dir" "$bin" \
  || stop "They do not build against the libraries in $bin. Were those built on another system, or is the version another than $LLAMA_TAG? Run $0 again and choose the download."
# kept only now, so that a folder that does not work is not found again
keep LLAMA_DIR "$dir"
keep LLAMA_BIN "$bin"

bold "4 of 4: a test"
E=target/release/elbowroom
if [ ! -f "$MODEL" ] || [ ! -x "$E" ]; then
  note "needs the model and the engine, which ./install.sh sets up; left out for now."
else
  echo "  Two tokens through llama.cpp, then every kind of layer of the engine against them, on the processor."
  echo "  It reads the model into RAM and writes 1 GB to ref/setup-llama, which it deletes again."
  ask "[r]un it, [s]kip or [q]uit? (r)" rsq; [ "$answer" != q ] || stop
  if [ "$answer" = r ]; then
    out=ref/setup-llama
    if (( dry )); then echo "  would run it"
    else
      mkdir -p "$out" || stop "ref/ cannot be written to."
      printf 'Elbowroom' > "$out/prompt.txt"
      target/dump-ref "$MODEL" "$out/prompt.txt" "$out/dump" --steps --names all > "$out/dump.log" 2>&1 \
        || { tail -5 "$out/dump.log"; stop "llama.cpp did not run the model. The log is $out/dump.log."; }
      bad=''
      for c in gdn ffn attn engram forward; do
        if "$E" "check-$c" "$MODEL" "$out/dump" > "$out/$c.log" 2>&1; then ok "check-$c"; else bad+=" $c"; note "check-$c failed: $(tail -1 "$out/$c.log")"; fi
      done
      rm -rf "$out/dump"
      [ -z "$bad" ] || stop "The engine cannot be compared with this llama.cpp yet. The logs are in $out/. $LLAMA_TAG is the version that was tried."
      rm -rf "$out"
    fi
  fi
fi

bold "Done"
if (( dry )); then echo "  Nothing was changed."
else echo "  CONTRIBUTING.md, \"Comparing with llama.cpp\", has what to do with it."; fi
