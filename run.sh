#!/usr/bin/env bash
# Starts the server with the settings in elbowroom.conf. Flags given here go before those settings: ./run.sh --temp=0 --port=8080
#   ./run.sh --show    print the command and do not run it
set -euo pipefail
cd "$(dirname "$0")"
die() { echo "run.sh: $*" >&2; exit 1; }
[ -f elbowroom.conf ] || die "no elbowroom.conf here. Run ./install.sh first, or copy elbowroom.conf.example and fill in MODEL."
LEAVE_MIB=2048 GIVE_BACK=512 VRAM_MIB='' CTX=131072 DRAFT=3 COPIES=16 PORT=9931 MODEL='' MMPROJ='' DRAFT_MODEL='' LARGE_PAGES=0
. ./elbowroom.conf
bin=target/release/elbowroom
[ -x "$bin" ] || die "the engine is not built. Run ./install.sh, or cargo build --release."
[ -n "$MODEL" ] || die "MODEL is empty in elbowroom.conf."
[ -f "$MODEL" ] || die "no such model file: $MODEL"
for v in ${VRAM_MIB:+VRAM_MIB} LEAVE_MIB GIVE_BACK CTX DRAFT COPIES PORT; do [[ ${!v} =~ ^[0-9]+$ ]] || die "$v must be a whole number, not '${!v}'."; done

# Mistral 5 Nano has an image encoder of its own, and its draft block is a file too: both are looked for next to the model's.
# The start of the file names the architecture
note=''
if LC_ALL=C grep -qa nemochonk <(head -c 4096 "$MODEL"); then
  # MMPROJ may still be that of another model
  if [ -n "$MMPROJ" ] && [ "$(dirname "$MMPROJ")" != "$(dirname "$MODEL")" ]; then
    MMPROJ=''
    for f in "$(dirname "$MODEL")"/mmproj-*.gguf; do [ ! -f "$f" ] || MMPROJ=$f; done
    [ -n "$MMPROJ" ] || note="Mistral 5 Nano: started without images, as its image encoder (mmproj-BF16.gguf) is not next to the model"
  fi
  if (( DRAFT > 0 )) && [ -z "$DRAFT_MODEL" ]; then
    for f in "$(dirname "$MODEL")"/mtp-*.gguf; do [ ! -f "$f" ] || DRAFT_MODEL=$f; done
    [ -n "$DRAFT_MODEL" ] || { DRAFT=0; note="${note:+$note. }Mistral 5 Nano: no draft block (mtp-*.gguf) next to the model, so replies are slower"; }
  fi
  (( DRAFT > 0 )) || DRAFT_MODEL=''
else
  DRAFT_MODEL=''
  # or that of Mistral 5 Nano: its name is at the start of the file
  if [ -f "$MMPROJ" ] && LC_ALL=C grep -qa NemoChonk <(head -c 4096 "$MMPROJ"); then
    MMPROJ=''
    for f in "$(dirname "$MODEL")"/mmproj-*.gguf; do [ ! -f "$f" ] || MMPROJ=$f; done
    [ -n "$MMPROJ" ] || note="Qwen4: started without images, as MMPROJ is the image encoder of Mistral 5 Nano. ./install.sh sets the right one"
  fi
fi

# only the blocks of Mistral 5 Nano's experts are made of them
[[ $LARGE_PAGES =~ ^[01]$ ]] || die "LARGE_PAGES must be 0 or 1, not '$LARGE_PAGES'."
[ "$LARGE_PAGES" = 0 ] || export ELBOW_LARGE_PAGES=1

# the card with the most memory, as an integrated GPU has little of its own
total=${VRAM_MIB:-0}
[ -n "$VRAM_MIB" ] || for f in /sys/class/drm/card*/device/mem_info_vram_total; do
  [ -r "$f" ] || continue
  mib=$(( $(<"$f") >> 20 ))
  if (( mib > total )); then total=$mib; fi
done
(( total > 0 )) || die "no AMD card found. For another card, set VRAM_MIB in elbowroom.conf."
vram=$(( total - LEAVE_MIB ))
(( vram >= 9000 )) || die "only $vram MiB would be left for the engine; it has not been run with less than 9000."

# the engine takes the first of two equal flags, so the ones given here go before those of the file
show=0; if [ "${1:-}" = --show ]; then show=1; shift; fi
args=(serve "$MODEL" "$@" --port="$PORT" --ctx="$CTX" --vram="$vram" --pin --draft="$DRAFT" --draft-vocab=65536 --copies="$COPIES" --give-back="$GIVE_BACK")
[ -z "$MMPROJ" ] || [ -f "$MMPROJ" ] || die "no such image encoder file: $MMPROJ"
[ -z "$MMPROJ" ] || args+=(--mmproj="$MMPROJ")
[ -z "$DRAFT_MODEL" ] || [ -f "$DRAFT_MODEL" ] || die "no such draft block file: $DRAFT_MODEL"
[ -z "$DRAFT_MODEL" ] || args+=(--draft-model="$DRAFT_MODEL")
if (( show )); then [ "$LARGE_PAGES" = 0 ] || printf "ELBOW_LARGE_PAGES=1 "; printf '%q ' "$bin" "${args[@]}"; echo; exit 0; fi
shared=", more when other programs need it"
case " ${args[*]} " in *' --give-back=0 '*) shared='' ;; esac
[ -z "$note" ] || echo "$note"
echo "card: $total MiB, $vram for the engine, $LEAVE_MIB left for everything else$shared"
exec "$bin" "${args[@]}"
