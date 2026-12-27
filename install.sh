#!/usr/bin/env bash
# Installs what Elbowroom needs, one part at a time. For each part: install it, skip it, or stop.
#   ./install.sh             go through the parts
#   ./install.sh --dry-run   the same questions, nothing is changed
# Nothing here uses sudo. Stop at any point and run it again: what is there already is found.
set -uo pipefail
cd "$(dirname "$0")"

RUST_MIN=1.90   # the oldest that was tried; Cargo.toml has it too
ROCM_VERSION=10.0.0
ROCM_INDEX=https://stable.repo.amd.com/rocm/whl-next/

dry=0
case "${1:-}" in
  '') ;;
  --dry-run) dry=1 ;;
  *) sed -n '2,5p' "$0" | cut -c3-; exit 2 ;;
esac

bold() { printf '\n\033[1m%s\033[0m\n' "$*"; }
ok()   { echo "  ok: $*"; }
note() { echo "  note: $*"; }
stop() { echo; echo "Stopped. ${1:-Run ./install.sh again to go on.}"; exit "${2:-1}"; }

# ask "question" "letters": the answer in $answer; the first letter is the default; no more input means stop
ask() {
  while true; do
    printf '  %s ' "$1"
    read -r answer || { echo; stop "No answer to read." ; }
    answer=${answer:-${2:0:1}}; answer=${answer,,}
    case "$answer" in ["$2"]) return ;; esac
  done
}
offer() { ask "[i]nstall, [s]kip or [q]uit? (i)" isq; [ "$answer" != q ] || stop; [ "$answer" = i ]; }
run() { if (( dry )); then echo "  would run: $*"; else "$@"; fi; }

# keep KEY VALUE: writes a setting to elbowroom.conf
keep() {
  if (( dry )); then echo "  would set $1=$2 in elbowroom.conf"; return; fi
  [ -f elbowroom.conf ] || cp elbowroom.conf.example elbowroom.conf
  local line; line="$1=$(printf %q "$2")"; [ -n "$2" ] || line="$1="
  # a file from before this setting was there
  grep -q "^$1=" elbowroom.conf || { [ -z "$(tail -c1 elbowroom.conf)" ] || echo; echo "$1="; } >> elbowroom.conf
  { while IFS= read -r l || [ -n "$l" ]; do case "$l" in "$1="*) printf '%s\n' "$line" ;; *) printf '%s\n' "$l" ;; esac; done < elbowroom.conf; } > elbowroom.conf.new && mv elbowroom.conf.new elbowroom.conf
}

# editor_settings KIT ARCH: tells clangd, which many editors use, how the kernels are compiled. The build does not read it.
editor_settings() {
  local mark='# written by install.sh'
  if [ -f .clangd ] && [ "$(head -1 .clangd)" != "$mark" ]; then note "there is a .clangd here already; left as it is."; return; fi
  if (( dry )); then echo "  would write .clangd, so that editors find the kit"; return; fi
  cat > .clangd <<EOF
$mark
If:
  PathMatch: kernels/.*\\.hip
CompileFlags:
  Add: ["-xhip", "--cuda-device-only", "-std=c++17", "--offload-arch=$2", "--rocm-path=$1/_rocm_sdk_devel", "-I$1/_rocm_sdk_core/include"]
EOF
}

(( dry )) && echo "Dry run: nothing will be changed."

bold "1 of 6: this machine"
[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || stop "Elbowroom runs on 64-bit x86 Linux only for now."
best=0 card_arch=''
for p in /sys/class/kfd/kfd/topology/nodes/*/properties; do
  [ -r "$p" ] || continue
  v=$(awk '$1 == "gfx_target_version" { print $2 }' "$p"); s=$(awk '$1 == "simd_count" { print $2 }' "$p")
  if [ "${v:-0}" -gt 0 ] && [ "${s:-0}" -gt "$best" ]; then
    best=$s; card_arch=$(printf 'gfx%d%x%x' $((v / 10000)) $((v / 100 % 100)) $((v % 100)))
  fi
done
vram=0
for f in /sys/class/drm/card*/device/mem_info_vram_total; do [ -r "$f" ] && m=$(( $(<"$f") >> 20 )) && (( m > vram )) && vram=$m; done
case "$card_arch" in
  gfx1201) ok "card $card_arch, $vram MiB" ;;
  gfx1200) note "card $card_arch, $vram MiB. The kernels compile for it, but it is untested." ;;
  '') note "no AMD card found that ROCm can use. The engine will not run here." ;;
  *) note "card $card_arch, $vram MiB. Only RDNA 4 (gfx1200, gfx1201) works for now; see docs/PORTING.md." ;;
esac
(( vram == 0 || vram >= 15000 )) || note "Q6 and Q5 want a 16 GB card. Smaller quants for smaller cards are planned."
[ ! -e /dev/kfd ] || { [ -r /dev/kfd ] && [ -w /dev/kfd ]; } || note "you may not use /dev/kfd. Add yourself to its group ($(stat -c %G /dev/kfd)) and log in again."
ram=$(awk '/^MemTotal/ { print int($2 / 1048576) }' /proc/meminfo)
# the system keeps some of what is built in: 64 GB show as 60 to 62 GiB
if (( ram >= 44 )); then ok "$ram GiB of RAM"
elif (( ram >= 28 )); then note "$ram GiB of RAM. Take Q5 in part 6: with it the engine holds about 24 GiB while it runs. Tried under a memory limit, not on such a machine."
else note "$ram GiB of RAM is too little: the engine holds about 24 GiB with Q5, 26 with Q6."; fi
ask "[c]ontinue or [q]uit? (c)" cq; [ "$answer" = c ] || stop

bold "2 of 6: basic tools"
missing=()
# c++ for its headers: the kernels are compiled with them
for t in cc c++ curl python3; do command -v "$t" > /dev/null || missing+=("$t"); done
if [ ${#missing[@]} -eq 0 ]; then
  ok "C and C++ compilers, curl and python3 are already here; nothing to install."
  python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' || stop "python3 is too old; 3.10 or newer is needed."
else
  echo "  missing: ${missing[*]}. These come from your system, so install them yourself, for example:"
  echo "    Fedora:         sudo dnf install gcc gcc-c++ curl python3"
  echo "    Debian, Ubuntu: sudo apt install gcc g++ curl python3 python3-venv"
  echo "    Arch:           sudo pacman -S gcc curl python"
  stop "Then run ./install.sh again."
fi

bold "3 of 6: Rust"
[ -x "$HOME/.cargo/bin/cargo" ] && PATH="$HOME/.cargo/bin:$PATH"
rust=''
# look_at_rust: puts the version in $rust if cargo and rustc both run and are new enough, else says what is wrong
look_at_rust() {
  local v how=''
  command -v rustup > /dev/null && how=" Run: rustup update stable && rustup default stable"
  if ! cargo --version > /dev/null 2>&1 || ! v=$(rustc --version 2> /dev/null); then
    note "cargo is here ($(command -v cargo)), but Rust does not run.$how"; return
  fi
  v=${v#rustc }; v=${v%% *}
  if [ "$(printf '%s\n' "$RUST_MIN" "$v" | sort -V | head -1)" != "$RUST_MIN" ]; then
    note "Rust $v is here ($(command -v rustc)); $RUST_MIN or newer is needed.$how"; return
  fi
  rust=$v
}
had=''
if command -v cargo > /dev/null; then
  had=1; look_at_rust
  [ -z "$rust" ] || ok "Rust $rust is already here ($(command -v cargo)) and new enough; nothing to install."
fi
# a rustup that is here is the user's to update; a system's own package may have nothing newer
if [ -z "$rust" ] && ! { [ -n "$had" ] && command -v rustup > /dev/null; }; then
  echo "  Rust builds the engine. From https://rustup.rs, into ~/.rustup and ~/.cargo, about 1 GB."
  [ -z "$had" ] || echo "  The Rust that is here stays as it is, and stays the one your shell uses."
  if offer; then
    if (( dry )); then echo "  would fetch https://sh.rustup.rs and run it"; else
      tmp=$(mktemp) && curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs -o "$tmp" && sh "$tmp" -y --profile minimal --no-modify-path
      r=$?; rm -f "$tmp"; (( r == 0 )) || stop "Rust was not installed."
      PATH="$HOME/.cargo/bin:$PATH"; look_at_rust
      note "to use this Rust in your own shell, put ~/.cargo/bin first in your PATH."
    fi
  fi
fi

bold "4 of 6: AMD's ROCm kit"
sdk=''
[ ! -f elbowroom.conf ] || sdk=$(. ./elbowroom.conf; echo "${ROCM_SDK:-}")
has_kit() { [ -x "$1/_rocm_sdk_devel/llvm/bin/clang++" ] && [ -d "$1/_rocm_sdk_core/lib" ]; }
if [ -z "$sdk" ] || ! has_kit "$sdk"; then
  sdk=''
  for d in "$PWD"/rocm/lib/python3*/site-packages "$HOME"/.local/lib/python3*/site-packages; do
    if has_kit "$d"; then sdk=$d; break; fi
  done
fi
if [ -n "$sdk" ]; then
  ok "the ROCm kit is already here; nothing to install. It is in $sdk"
  kit=$(head -1 "$sdk/_rocm_sdk_devel/.info/version" 2> /dev/null)
  [ "$kit" = "$ROCM_VERSION" ] || note "its version is ${kit:-unknown}; the engine was tested with $ROCM_VERSION. It may work all the same."
else
  echo "  The compiler for the card and its runtime, version $ROCM_VERSION. From AMD ($ROCM_INDEX),"
  echo "  about 1 GB to fetch and 4 GB unpacked, into the folder rocm/ here. Delete that folder to be rid of it."
  if offer; then
    if (( dry )); then
      echo "  would make a Python environment in rocm/ and install rocm[devel]==$ROCM_VERSION into it"
    else
      python3 -m venv rocm || stop "Python could not make an environment (on Debian and Ubuntu: install python3-venv)."
      rocm/bin/pip install --index-url "$ROCM_INDEX" "rocm[devel]==$ROCM_VERSION" || stop "The ROCm kit was not installed."
      rocm/bin/python -m rocm_sdk init || stop "The ROCm kit could not be unpacked."
      for d in "$PWD"/rocm/lib/python3*/site-packages; do has_kit "$d" && sdk=$d; done
      [ -n "$sdk" ] || stop "The ROCm kit is not where it should be after the install."
    fi
  fi
fi
[ -z "$sdk" ] || keep ROCM_SDK "$sdk"
case "$card_arch" in gfx120*) keep GPU_ARCH "$card_arch" ;; esac
if [ -n "$sdk" ]; then
  case "$card_arch" in gfx120*) editor_settings "$sdk" "$card_arch" ;; *) editor_settings "$sdk" gfx1201 ;; esac
fi

bold "5 of 6: the engine"
if [ -z "$rust" ] || [ -z "$sdk" ]; then
  note "needs a working Rust, $RUST_MIN or newer, and the ROCm kit; left out for now."
else
  echo "  Builds it in target/, about a minute. Cargo fetches a few small libraries from crates.io the first time."
  if offer; then
    arch=gfx1201; case "$card_arch" in gfx120*) arch=$card_arch ;; esac
    run env ELBOW_ROCM_SDK="$sdk" ELBOW_GPU_ARCH="$arch" cargo build --release --locked || stop "The build failed."
    if [ -e /dev/kfd ]; then run target/release/elbowroom selftest || stop "The engine is built, but the card did not answer as it should."; fi
  fi
fi

bold "6 of 6: the model"
model='' new=''
[ ! -f elbowroom.conf ] || model=$(. ./elbowroom.conf; echo "${MODEL:-}")
if [ -n "$model" ] && python3 -I tools/model.py check "$model" > /dev/null; then
  ok "the model is already set up: $model"
  ask "[k]eep it or choose [a]nother? (k)" ka; [ "$answer" = k ] || model=''
else
  model=''
fi
if [ -z "$model" ]; then
  new=1 fits=6; (( ram >= 44 )) || fits=5
  echo "  Qwen4-35B-A3B by Unsloth (Apache 2.0), from huggingface.co. Two versions:"
  echo "    Q6  closest to the original; for 48 GB of RAM or more. 49 GiB of disk"
  echo "    Q5  holds 2 GiB less RAM, which suits 32 GB. 46 or 40 GiB of disk"
  ask "Q[6] or Q[5]? ($fits)" "$fits$((11 - fits))"
  quant=q6 name=Qwen4-35B-A3B-UD-Q6_K_XL size=49 usual_way=p
  if [ "$answer" = 5 ]; then
    quant=q5 name=Qwen4-35B-A3B-UD-Q5_K_XL size=40
    echo "  Q5's lookup table can be the one of Q6. That comes a little closer to Q6 at the same speed and RAM, for 6 GiB more disk."
    ask "the table of Q[6] or the [s]tandard one? (6)" 6s
    if [ "$answer" = 6 ]; then
      quant=q5-q8table name=$name-Q8_0-table size=46 usual_way=d
      echo "  Download links the parts that are in ~/models or beside the new folder, and fetches only the others."
    fi
  fi
  usual=$HOME/models/$name into=$usual pointed=''
  while [ -z "$model" ]; do
    letters=pdsq; [ "$usual_way" = p ] || letters=dpsq
    ask "[d]ownload it to a folder you choose, [p]oint to a folder that has it, [s]kip or [q]uit? ($usual_way)" "$letters"
    case "$answer" in
      q) stop ;;
      s) break ;;
      d)
        echo "  It can be any folder, on any disk; other programs, such as llama.cpp, can use the files from there too."
        printf '  folder (%s): ' "${into/#$HOME/\~}"; read -r where || stop "No answer to read."
        into=${where:-$into}; into=${into/#\~/$HOME}
        if (( dry )); then echo "  would fetch it into $into"; break; fi
        # the folder of a download that broke off is offered again
        model=$(python3 -I tools/model.py download --quant="$quant" "$into" ${pointed:+"$pointed"}) || { model=''; compgen -G "$into/*.part" > /dev/null || into=$usual; } ;;
      p)
        printf '  folder (~/models): '; read -r where || stop "No answer to read."
        where=${where:-$HOME/models}; where=${where/#\~/$HOME}
        model=$(python3 -I tools/model.py check "$where" --quant="$quant") || model=''
        if [ -n "$model" ]; then
          ask "read all $size GiB to check the checksums too? A few minutes at most on a fast disk. [n]o or [y]es? (n)" ny
          if [ "$answer" = y ]; then python3 -I tools/model.py check "$model" --quant="$quant" --sha > /dev/null || model=''; fi
        elif [ "$quant" = q5-q8table ]; then
          pointed=$where; echo "  If its parts are there under their own names, choose download: it links them."
        fi ;;
    esac
  done
fi
if [ -n "$model" ]; then
  keep MODEL "$model"
  copies=''; [ ! -f elbowroom.conf ] || copies=$(. ./elbowroom.conf; echo "${COPIES:-16}")
  if [ -n "$new" ] && (( ram < 44 )) && [ "${copies:-16}" = 16 ]; then
    keep COPIES 4; note "COPIES is 4 in place of 16, to hold 750 MiB less RAM. Going back in a long conversation may read more of it again."
  fi
  echo "  To read images it needs one more file, mmproj-BF16.gguf, 0.9 GB."
  enc=''
  [ ! -f elbowroom.conf ] || enc=$(. ./elbowroom.conf; echo "${MMPROJ:-}")
  [ -f "$enc" ] || enc=$(find "$(dirname "$model")" "$HOME/models" -maxdepth 3 -name mmproj-BF16.gguf -size 902822144c 2> /dev/null | head -1)
  if [ -n "$enc" ]; then
    ok "already here: $enc"; keep MMPROJ "$enc"
  else
    while [ -z "$enc" ]; do
      ask "[d]ownload it next to the model, [p]oint to a file or folder that has it, [s]kip or [q]uit? (d)" dpsq
      case "$answer" in
        q) stop ;;
        s) break ;;
        d)
          if (( dry )); then echo "  would fetch it next to the model"; break; fi
          enc=$(python3 -I tools/model.py image-encoder "$(dirname "$model")") || enc='' ;;
        p)
          printf '  file or folder: '; read -r where || stop "No answer to read."
          [ -z "$where" ] || enc=$(python3 -I tools/model.py find-encoder "$where") || enc='' ;;
      esac
    done
    if [ -n "$enc" ]; then ok "$enc"; keep MMPROJ "$enc"; elif [ "$answer" = s ]; then note "images are off for now."; fi
  fi
fi

bold "Done"
if (( dry )); then echo "  Nothing was changed."
elif [ -n "$model" ] && [ -x target/release/elbowroom ]; then echo "  Start it with ./run.sh. Settings are in elbowroom.conf."
else echo "  Something was left out. Run ./install.sh again when you want the rest."; fi
