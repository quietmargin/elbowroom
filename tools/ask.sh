# What install.sh and tools/setup-llama.sh share: questions, messages, settings. Both read it with `.`,
# in the main folder and with $dry set to 1 for a dry run.
# shellcheck shell=bash
bold() { printf '\n\033[1m%s\033[0m\n' "$*"; }
ok()   { echo "  ok: $*"; }
note() { echo "  note: $*"; }
stop() { echo; echo "Stopped. ${1:-Run $0 again to go on.}"; exit "${2:-1}"; }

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
